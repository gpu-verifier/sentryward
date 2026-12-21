# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/chunk_delta_bwd.py (tilelang_chunk_gated_delta_rule_bwd_dhu, use_gk, dht and dh0, scale DK^-0.5); the TileLang kernel body defines the operator computed here.
"""Reverse over chunks n = NT-1 .. 0 with state dh (start dht): dh_out[n] = dh; dv2_n = K_n dh + dv_n;
dh = dh * exp2(GK[last token of n])[:, None] + scale Q_n^T dO_n - W_n^T dv2_n.  dh0 = final dh.  scale = 128^-0.5."""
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


def reference(Q, K, W, GK, dht, dO, dv):
    q, k, w, gk, do, dvv = chunks(Q), chunks(K), chunks(W), chunks(GK), chunks(dO), chunks(dv)
    scale = 128 ** -0.5
    n = q.shape[2]
    dh = dht.float()                                                  # [b, h, K, V]
    dhs, dv2s = [None] * n, [None] * n
    for i in range(n - 1, -1, -1):
        dhs[i] = dh
        dv2 = k[:, :, i] @ dh + dvv[:, :, i]
        dv2s[i] = dv2
        dh = dh * torch.exp2(gk[:, :, i, C - 1]).unsqueeze(-1) + scale * (q[:, :, i].transpose(-1, -2) @ do[:, :, i]) \
            - w[:, :, i].transpose(-1, -2) @ dv2
    dh_out = torch.stack(dhs, 1).to(torch.bfloat16)                   # [b, n, h, K, V]
    dv2 = unchunk(torch.stack(dv2s, 2)).to(torch.bfloat16)
    return dh_out, dh, dv2

