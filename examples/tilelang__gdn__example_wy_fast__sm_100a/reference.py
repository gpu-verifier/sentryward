# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gdn/example_wy_fast.py (tilelang_recompute_w_u_fwd; fla recompute_w_u_fwd:
# U = A @ bf16(V * beta), W = A @ bf16(K * beta * exp(g)), per 64-token chunk)
import torch


def reference(K, V, Beta, G, A):
    b, s, h, dk = K.shape
    dv = V.shape[-1]
    c = 64
    nc = s // c
    k = K.float().reshape(b, nc, c, h, dk).permute(0, 1, 3, 2, 4)
    v = V.float().reshape(b, nc, c, h, dv).permute(0, 1, 3, 2, 4)
    beta = Beta.float().reshape(b, nc, c, h).permute(0, 1, 3, 2).unsqueeze(-1)
    eg = torch.exp(G.reshape(b, nc, c, h).permute(0, 1, 3, 2)).unsqueeze(-1)
    a = A.float().reshape(b, nc, c, h, c).permute(0, 1, 3, 2, 4)
    u = a @ (v * beta).to(torch.bfloat16).float()
    w = a @ (k * beta * eg).to(torch.bfloat16).float()
    w = w.permute(0, 1, 3, 2, 4).reshape(b, s, h, dk).to(torch.bfloat16)
    u = u.permute(0, 1, 3, 2, 4).reshape(b, s, h, dv).to(torch.bfloat16)
    return w, u
