# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/chunk_intra_token_parallel.py (tilelang_chunk_kda_fwd_intra_token_parallel, chunk 64, sub-chunk 16); the TileLang kernel body defines the operator computed here.
"""For token t in sub-chunk s (16 tokens) of chunk c (64 tokens), E = exp2(GK[t] - GK[j]):
Aqk[t, j - 64c] = sum_k Q[t] K[j] E for j in s with j <= t, other columns 0;
Akk[t, j - 16s] = sum_k beta[t] K[t] K[j] E for j in s with j < t, other columns 0."""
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


def reference(Q, K, GK, Beta):
    b, s, h, d = Q.shape
    q, k, g = chunks(Q), chunks(K), chunks(GK)                       # [b, h, n, 64, d]
    E = torch.exp2(g.unsqueeze(-2) - g.unsqueeze(-3))               # [.., t, j, d]
    P = (q.unsqueeze(-2) * k.unsqueeze(-3) * E).sum(-1)             # [.., t, j]
    i = torch.arange(C, device=Q.device).reshape(C, 1)
    j = torch.arange(C, device=Q.device).reshape(1, C)
    m = (i // 16 == j // 16) & (j <= i)
    aqk = unchunk(torch.where(m, P, 0.0)).to(torch.bfloat16)
    SC = 16
    qs = K.float().reshape(b, s // SC, SC, h, d).permute(0, 3, 1, 2, 4)
    gs = GK.float().reshape(b, s // SC, SC, h, d).permute(0, 3, 1, 2, 4)
    bs = Beta.float().reshape(b, s // SC, SC, h).permute(0, 3, 1, 2)
    Es = torch.exp2(gs.unsqueeze(-2) - gs.unsqueeze(-3))
    Pk = (qs.unsqueeze(-2) * qs.unsqueeze(-3) * Es).sum(-1) * bs.unsqueeze(-1)
    akk = torch.where(ge_mask(SC, strict=True, device=Q.device), Pk, 0.0)
    akk = akk.permute(0, 2, 3, 1, 4).reshape(b, s, h, SC).to(torch.bfloat16)
    return aqk, akk

