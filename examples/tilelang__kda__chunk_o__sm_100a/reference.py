# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/chunk_o.py (tilelang_chunk_fwd_o, scale DK^-0.5); the TileLang kernel body defines the operator computed here.
"""Per chunk n: O_n = (scale Q_n * exp2(GK_n)) HIDDEN[n] + tril(A_n) V_n, bf16.  scale = 128^-0.5."""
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


def reference(Q, V, GK, A, HIDDEN):
    q, v, g, a = chunks(Q), chunks(V), chunks(GK), chunks(A)
    hid = HIDDEN.float().permute(0, 2, 1, 3, 4)                      # [b, h, n, K, V]
    a = torch.where(ge_mask(C, device=Q.device), a, 0.0)
    o = (q * (128 ** -0.5) * torch.exp2(g)) @ hid + a @ v
    return unchunk(o).to(torch.bfloat16)

