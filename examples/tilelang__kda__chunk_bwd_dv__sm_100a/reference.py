# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/chunk_bwd_dv.py (tilelang_chunk_bwd_kernel_dv_local; fla chunk_bwd_dv_local:
# dv = tril(A)^T @ do within each 64-token chunk).
"""dv[b, c*64 + i, h, :] = sum_{j >= i} A[b, c*64 + j, h, i] * DO[b, c*64 + j, h, :], rounded to bf16."""
import torch


def reference(DO, A):
    b, s, h, dv = DO.shape
    c = 64
    a = A.float().reshape(b, s // c, c, h, c).permute(0, 1, 3, 2, 4)     # [b, n, h, j, i]
    do = DO.reshape(b, s // c, c, h, dv).permute(0, 1, 3, 2, 4)           # [b, n, h, j, v]
    j = torch.arange(c, device=DO.device).reshape(c, 1)
    i = torch.arange(c, device=DO.device).reshape(1, c)
    a = torch.where(j >= i, a, 0.0)
    out = a.transpose(-1, -2) @ do                                          # [b, n, h, i, v]
    return out.permute(0, 1, 3, 2, 4).reshape(b, s, h, dv).to(torch.bfloat16)
