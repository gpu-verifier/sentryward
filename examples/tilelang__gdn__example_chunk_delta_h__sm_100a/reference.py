# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gdn/example_chunk_delta_h.py (tilelang_chunk_gated_delta_rule_fwd_h, use_g, no initial state,
# store_final_state, save_new_value; fla chunk_gated_delta_rule_fwd_h)
"""Per head, state S_0 = 0; for chunk c: h[c] = bf16(S_c); v_c = U_c - W_c @ bf16(S_c) (stored as V_new);
S_{c+1} = S_c exp(g_last) + K_c^T @ bf16(v_c * exp(g_last - g_i) [g_last - g_i <= 0]); final_state = S_8 (f32)."""
import torch


def reference(K, W, U, G):
    b, s, h, dk = K.shape
    dv = U.shape[-1]
    c = 64
    nc = s // c
    k = K.float().permute(0, 2, 1, 3)       # [b, h, s, dk]
    w = W.float().permute(0, 2, 1, 3)
    u = U.float().permute(0, 2, 1, 3)
    g = G.permute(0, 2, 1)                  # [b, h, s]
    state = torch.zeros(b, h, dk, dv, device=K.device, dtype=torch.float32)
    hs, vs = [], []
    for i in range(nc):
        sb = state.to(torch.bfloat16).float()
        hs.append(sb)
        vn = u[:, :, i * c:(i + 1) * c] - w[:, :, i * c:(i + 1) * c] @ sb
        vs.append(vn)
        gc = g[:, :, i * c:(i + 1) * c]
        gl = g[:, :, (i + 1) * c - 1:(i + 1) * c]
        d = gl - gc
        vg = torch.where(d.unsqueeze(-1) <= 0, vn * torch.exp(d).unsqueeze(-1), 0.0)
        state = state * torch.exp(gl).unsqueeze(-1) + k[:, :, i * c:(i + 1) * c].transpose(-1, -2) @ vg.to(torch.bfloat16).float()
    hh = torch.stack(hs, dim=1).to(torch.bfloat16)                          # [b, nc, h, dk, dv]
    vv = torch.cat(vs, dim=2).permute(0, 2, 1, 3).to(torch.bfloat16)       # [b, s, h, dv]
    return hh, state, vv
