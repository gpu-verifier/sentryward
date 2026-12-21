# Source (upstream test reference): fla-org/flash-linear-attention at f03cb3ae6a6a4dc0c3a7792ae1dcb6c42de2d2d2 (the fla
#   commit the example names, L12), fla/ops/common/chunk_delta_h.py:
#   chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64 L205-L394 (USE_G, USE_INITIAL_STATE, USE_FINAL_STATE_GRADIENT) and
#   the wrapper chunk_gated_delta_rule_bwd_dhu L444-L493 (BT = 64; dh bf16 like q, dh0 float32, dv2 like dv);
#   safe_exp(x) = exp(where(x <= 0, x, -inf)) in fla/ops/utils/op.py L27-L29.
# Example: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gdn/example_chunk_delta_bwd.py
#   run_test L405-L488 compares the TileLang kernel (L186-L353) with fla's chunk_gated_delta_rule_bwd_dhu (L449);
#   main() L548-L570: bf16 Q/K/W/dht/dO/dv and dh/dv2, f32 G and dh0, chunk 64, scale DK**-0.5, use_g,
#   use_initial_state, use_final_state_gradient; compiled at B=1, S=512, H=8, DK=DV=128.
"""Gated delta-rule backward through the chunk states (fla chunk_gated_delta_rule_bwd_dhu).

Backward over chunks n = NT-1 .. 0 of each (b, h), with the running state gradient D (f32, [K, V]) starting at dht:
  dh[n]  = bf16(D)                                               (stored before chunk n's update, L284-L295)
  dv'_n  = (K_n bf16(D)) * safe_exp(g_last - g_t)[:, None] + dv_n   (L318-L339)
  dv2[n] = bf16(dv'_n)                                           (L341)
  D      = D * exp(g_last) + (Q_n * exp(g_t) * scale)^T dO_n - W_n^T bf16(dv'_n)   (L345-L351)
  dh0    = D after chunk 0 (f32, L383-L394)
The bf16 roundings are the explicit casts of the fla kernel (b_dh.to(b_k.dtype), b_dv.to(b_w.dtype), the bf16 stores);
the q * exp(g) * scale term stays float32 in fla (b_q becomes float32 after the f32 gate multiply), so it is not
rounded here. Independent of the kernel's tiling (fla's 64-row K blocks and BV blocks only partition the same sums).
"""
import torch

C = 64
SCALE = 128 ** -0.5


def chunks(x):
    """[B, S, H, D] -> [B, NT, H, C, D] (f32)"""
    b, s, h, d = x.shape
    return x.float().reshape(b, s // C, C, h, d).permute(0, 1, 3, 2, 4)


def reference(Q, K, W, G, dht, dO, dv):
    b, s, nh, dk = Q.shape
    nt = s // C
    q, k, w, do, dvv = chunks(Q), chunks(K), chunks(W), chunks(dO), chunks(dv)
    g = G.float().reshape(b, nt, C, nh).permute(0, 1, 3, 2)          # [B, NT, H, C]
    D = dht.float()                                                   # [B, H, K, V]
    dh = [None] * nt
    dv2 = [None] * nt
    for n in reversed(range(nt)):
        Db = D.to(torch.bfloat16)
        dh[n] = Db
        gt = g[:, n]                                                  # [B, H, C]
        gl = gt[..., C - 1:]                                          # [B, H, 1]
        x = gl - gt
        gate = torch.where(x <= 0, torch.exp(x), torch.zeros_like(x))  # safe_exp
        dvn = (k[:, n] @ Db.float()) * gate.unsqueeze(-1) + dvv[:, n]  # [B, H, C, V]
        dvb = dvn.to(torch.bfloat16)
        dv2[n] = dvb
        qg = q[:, n] * torch.exp(gt).unsqueeze(-1) * SCALE            # [B, H, C, K]
        D = D * torch.exp(gl).unsqueeze(-1) + qg.transpose(-1, -2) @ do[:, n] - w[:, n].transpose(-1, -2) @ dvb.float()
    dh_out = torch.stack(dh, dim=1)                                   # [B, NT, H, K, V]
    dv2_out = torch.stack(dv2, dim=1).permute(0, 1, 3, 2, 4).reshape(b, s, nh, -1)
    return dh_out, D, dv2_out
