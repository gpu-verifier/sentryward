# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/wy_fast.py (tilelang_recompute_w_u_fwd, use_kg=True, use_qg=False); the TileLang kernel body defines the operator computed here.
"""Per chunk n: U = A_n (V_n beta_n); W = A_n (K_n beta_n exp2(G_n)); KG = K_n exp2(G[last token of n] - G_n); bf16."""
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


def reference(K, V, Beta, G, A):
    k, v, g, a = chunks(K), chunks(V), chunks(G), chunks(A)
    bt = chunks(Beta.unsqueeze(-1))
    u = a @ (v * bt)
    w = a @ (k * bt * torch.exp2(g))
    kg = k * torch.exp2(g[:, :, :, C - 1:C, :] - g)
    return unchunk(w).to(torch.bfloat16), unchunk(u).to(torch.bfloat16), unchunk(kg).to(torch.bfloat16)

