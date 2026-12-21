# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/chunk_bwd_gla_dA.py (tilelang_chunk_bwd_kernel_dv_local, scale 1.0); the TileLang kernel body defines the operator computed here.
"""dA[b, c*64+i, h, j] = scale * sum_v DO[b, c*64+i, h, v] * V[b, c*64+j, h, v] for i >= j, else 0 (f32); scale = 1.0."""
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


def reference(DO, V):
    do, v = chunks(DO), chunks(V)
    a = do @ v.transpose(-1, -2) * 1.0
    a = torch.where(ge_mask(C, device=DO.device), a, 0.0)
    return unchunk(a)

