# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gdn/example_chunk_scaled_dot_kkt.py (tilelang_chunk_scaled_dot_kkt_fwd, use_g=True, chunk 64;
# fla chunk_scaled_dot_kkt_fwd: kb = (k * beta).to(k.dtype); A = kb @ k^T * exp(g_i - g_j), strictly lower triangle)
"""A[b, c*64+i, h, j] = (sum_k bf16(Beta_i K_ik) K_jk) * exp(G_i - G_j) if i > j and G_i - G_j <= 0 else 0."""
import torch


def reference(K, Beta, G):
    b, s, h, dk = K.shape
    c = 64
    k = K.float().reshape(b, s // c, c, h, dk).permute(0, 1, 3, 2, 4)          # [b, n, h, i, k]
    beta = Beta.float().reshape(b, s // c, c, h).permute(0, 1, 3, 2)           # [b, n, h, i]
    g = G.reshape(b, s // c, c, h).permute(0, 1, 3, 2)                         # [b, n, h, i]
    kb = (k * beta.unsqueeze(-1)).to(torch.bfloat16).float()
    a = kb @ k.transpose(-1, -2)                                               # [b, n, h, i, j]
    gd = g.unsqueeze(-1) - g.unsqueeze(-2)
    i = torch.arange(c, device=K.device).reshape(c, 1)
    j = torch.arange(c, device=K.device).reshape(1, c)
    a = torch.where((gd <= 0) & (i > j), a * torch.exp(gd), 0.0)
    return a.permute(0, 1, 3, 2, 4).reshape(b, s, h, c).to(torch.bfloat16)
