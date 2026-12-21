# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gdn/example_cumsum.py (tilelang_chunk_local_cumsum_scalar, reverse=True, chunk 64; fla chunk_local_cumsum)
"""G_new[b, c*64 + i, h] = sum over j >= i in the same 64-chunk of G[b, c*64 + j, h] (written as a masked sum)."""
import torch


def reference(G):
    b, s, h = G.shape
    c = 64
    g = G.reshape(b, s // c, 1, c, h)
    i = torch.arange(c, device=G.device).reshape(1, 1, c, 1, 1)
    j = torch.arange(c, device=G.device).reshape(1, 1, 1, c, 1)
    return torch.where(j >= i, g, 0.0).sum(dim=3).reshape(b, s, h)
