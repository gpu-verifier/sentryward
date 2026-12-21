# Source (upstream test reference): fla 0.3.2 (flash-linear-attention, installed in the TileLang build venv: venv-tilelang/lib/python3.12/site-packages/fla/ops/common/chunk_o.py; copy in upstream/fla-0.3.2-chunk_o.py)
#   chunk_bwd_kernel_dqkwg L137-L282 (USE_G, USE_DW path) and the wrapper chunk_bwd_dqkwg L620-L680 (BT 64, BK = BV = 64,
#   NK = 2; dg buffer [NK, B, T, H], summed over NK by the wrapper and by the example before comparing).
# Example: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gdn/example_chunk_o_bwd.py run_test L362-L463 compares the TileLang kernel (L110-L359) with
#   fla's chunk_bwd_dqkwg (L404); main() L466-L489: bf16 inputs/outputs, f32 gates and dg, chunk 64, scale DK**-0.5,
#   use_g and use_dw, block_DK = block_DV = 64; compiled at B=1, S=512, H=8, DK=DV=128.
# The kernel writes the per-K-block dg (dg[bk], [NK, B, S, H]); the reference returns fla's per-block dg (the value of
# fla's dg buffer before the NK sum), so the sum over the first axis is the compared quantity of the example.
"""Gated chunk-o backward (fla chunk_bwd_dqkwg). Per 64-token chunk n of (b, h), rows t, s; K block kb (64 columns):
  dq = exp(g_t) * scale * dO h^T + bf16(dS) K,  dk = exp(g_last - g_t) * V dh^T + bf16(dS)^T Q,  dw = -dv h^T
  dS[t, s] = [t >= s] exp(g_t - g_s) * scale * <dO_t, V_s>
  dg[kb] = sum_k dq q - sum_k dk' k + rowsum(dS * QK^T) - colsum(dS * QK^T) + [t == last] (exp(g_last) sum h dh + sum dk' k)
  (dk' = the gated V dh^T term, QK^T and the sums over the block's 64 key columns)."""
import torch

C = 64
BK = 64
SCALE = 128 ** -0.5


def chunks(x):
    """[B, S, H, D] -> [B, NT, H, C, D] (f32)"""
    b, s, h, d = x.shape
    return x.float().reshape(b, s // C, C, h, d).permute(0, 1, 3, 2, 4)


def unchunk(x):
    """[B, NT, H, C, D] -> [B, S, H, D]"""
    b, n, h, c, d = x.shape
    return x.permute(0, 1, 3, 2, 4).reshape(b, n * c, h, d)


def reference(Q, K, V, h, G, dO, dh, dv):
    b, s, nh, dk_dim = K.shape
    n = s // C
    q, k, v, do, dvv = chunks(Q), chunks(K), chunks(V), chunks(dO), chunks(dv)
    hh, dhh = h.float(), dh.float()                                     # [B, NT, H, K, V]
    g = G.float().reshape(b, n, C, nh).permute(0, 1, 3, 2)              # [B, NT, H, C]
    g_last = g[..., C - 1:]                                             # [B, NT, H, 1]
    dq_h = do @ hh.transpose(-1, -2)                                    # [B, NT, H, C, K]
    dk_h = v @ dhh.transpose(-1, -2)
    ds = do @ v.transpose(-1, -2)                                       # [B, NT, H, C, C]
    dw = -(dvv @ hh.transpose(-1, -2))
    dq = dq_h * torch.exp(g).unsqueeze(-1) * SCALE
    dk = dk_h * torch.exp(-g + g_last).unsqueeze(-1)
    ii = torch.arange(C, device=K.device).reshape(C, 1)
    jj = torch.arange(C, device=K.device).reshape(1, C)
    ds = torch.where(ii >= jj, ds * torch.exp(g.unsqueeze(-1) - g.unsqueeze(-2)), 0.0) * SCALE
    dsb = ds.to(torch.bfloat16).float()
    last = (torch.arange(C, device=K.device) == C - 1)
    dgs = []
    for kb in range(dk_dim // BK):
        sl = slice(kb * BK, (kb + 1) * BK)
        qb, kb_, dqb, dkb = q[..., sl], k[..., sl], dq[..., sl], dk[..., sl]
        dg_last = (hh[..., sl, :] * dhh[..., sl, :]).sum((-1, -2)) * torch.exp(g_last[..., 0])   # [B, NT, H]
        dg = (dqb * qb).sum(-1) - (kb_ * dkb).sum(-1)                                            # [B, NT, H, C]
        dg_last = dg_last + (dkb * kb_).sum((-1, -2))
        ds2 = ds * (qb @ kb_.transpose(-1, -2))
        dg = dg + ds2.sum(-1) - ds2.sum(-2)
        dg = torch.where(last, dg + dg_last.unsqueeze(-1), dg)
        dgs.append(dg.permute(0, 1, 3, 2).reshape(b, s, nh))
    dq_out = dq + dsb @ k
    dk_out = dk + dsb.transpose(-1, -2) @ q
    return (unchunk(dq_out).to(torch.bfloat16), unchunk(dk_out).to(torch.bfloat16),
            unchunk(dw).to(torch.bfloat16), torch.stack(dgs, dim=0))
