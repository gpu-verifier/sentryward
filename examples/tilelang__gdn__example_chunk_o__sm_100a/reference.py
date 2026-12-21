# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gdn/example_chunk_o.py (tilelang_chunk_fwd_o, use_g, scale = DK^-0.5; fla chunk_fwd_o)
"""O_i = scale * ( (q_i @ h_chunk) exp(g_i) + sum_{j <= i, g_i - g_j <= 0} bf16((q_i . k_j) exp(g_i - g_j)) v_j ), bf16."""
import torch


def reference(Q, K, V, HIDDEN, G):
    b, s, h, dk = Q.shape
    dv = V.shape[-1]
    c = 64
    nc = s // c
    scale = dk ** -0.5
    q = Q.float().reshape(b, nc, c, h, dk).permute(0, 1, 3, 2, 4)            # [b, n, h, i, k]
    k = K.float().reshape(b, nc, c, h, dk).permute(0, 1, 3, 2, 4)
    v = V.float().reshape(b, nc, c, h, dv).permute(0, 1, 3, 2, 4)
    g = G.reshape(b, nc, c, h).permute(0, 1, 3, 2)                           # [b, n, h, i]
    hid = HIDDEN.float()                                                     # [b, n, h, k, v]
    o = (q @ hid) * torch.exp(g).unsqueeze(-1)
    a = q @ k.transpose(-1, -2)
    gd = g.unsqueeze(-1) - g.unsqueeze(-2)
    ii = torch.arange(c, device=Q.device).reshape(c, 1)
    jj = torch.arange(c, device=Q.device).reshape(1, c)
    a = torch.where((gd <= 0) & (ii >= jj), a * torch.exp(gd), 0.0).to(torch.bfloat16).float()
    o = (o + a @ v) * scale
    return o.permute(0, 1, 3, 2, 4).reshape(b, s, h, dv).to(torch.bfloat16)
