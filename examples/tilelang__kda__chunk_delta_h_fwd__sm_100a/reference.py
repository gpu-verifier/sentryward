# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/chunk_delta_h_fwd.py (tilelang_chunk_gated_delta_rule_fwd_h, use_gk, initial and final state, save_new_value); the TileLang kernel body defines the operator computed here.
"""Over chunks n = 0 .. NT-1 with state S (start initial_state, [K, V]): h[n] = S; V_new_n = U_n - W_n S;
S = S * exp2(GK[last token of n])[:, None] + K_n^T V_new_n.  final_state = S."""
import torch

C = 64


def chunks(x):
    """[B, S, H, D] -> [B, H, NT, C, D]"""
    b, s, h, d = x.shape
    return x.float().reshape(b, s // C, C, h, d).permute(0, 3, 1, 2, 4)


def unchunk(x):
    """[B, H, NT, C, D] -> [B, S, H, D]"""
    b, h, n, c, d = x.shape
    return x.permute(0, 2, 3, 1, 4).reshape(b, n * c, h, d)


def ge_mask(n, strict=False, device=None):
    i = torch.arange(n, device=device).reshape(n, 1)
    j = torch.arange(n, device=device).reshape(1, n)
    return (i > j) if strict else (i >= j)


def reference(K, W, U, GK, initial_state):
    k, w, u, gk = chunks(K), chunks(W), chunks(U), chunks(GK)
    n = k.shape[2]
    st = initial_state.float()
    hs, vs = [], []
    for i in range(n):
        hs.append(st)
        vn = u[:, :, i] - w[:, :, i] @ st
        vs.append(vn)
        st = st * torch.exp2(gk[:, :, i, C - 1]).unsqueeze(-1) + k[:, :, i].transpose(-1, -2) @ vn
    h = torch.stack(hs, 1).to(torch.float16)
    v_new = unchunk(torch.stack(vs, 2)).to(torch.float16)
    return h, st, v_new

