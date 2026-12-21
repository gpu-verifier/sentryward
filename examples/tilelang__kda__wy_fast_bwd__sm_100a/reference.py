# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/wy_fast_bwd.py (tilelang_wy_fast_bwd, f32); the TileLang kernel body defines the operator computed here.
"""Per chunk: kbg = K beta exp2(GK), vb = V beta; dA_acc = dw kbg^T + du vb^T; dkbg = A^T dw; dvb = A^T du;
dk2 = dkbg exp2(GK) beta + dk; dv = dvb beta; dbeta = sum_k dkbg K exp2(GK) + sum_v dvb V; dg2 = dkbg kbg + dg;
dA = -strict_tril(A^T (strict_tril(dA_acc) A^T))."""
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


def reference(K, V, Beta, GK, A, dw, du, dk, dg):
    k, v, g, a = chunks(K), chunks(V), chunks(GK), chunks(A)
    bt = chunks(Beta.unsqueeze(-1))
    e = torch.exp2(g)
    kbg = k * bt * e
    DW, DU = chunks(dw), chunks(du)
    da = DW @ kbg.transpose(-1, -2) + DU @ (v * bt).transpose(-1, -2)
    at = a.transpose(-1, -2)
    dkbg = at @ DW
    dvb = at @ DU
    dk2 = dkbg * e * bt + chunks(dk)
    dv = dvb * bt
    dbeta = (dkbg * k * e).sum(-1) + (dvb * v).sum(-1)              # [b, h, n, C]
    dg2 = dkbg * kbg + chunks(dg)
    m = ge_mask(C, strict=True, device=K.device)
    da = torch.where(m, da, 0.0)
    da = at @ (da @ at)
    da = torch.where(m, -da, 0.0)
    b, s, h = Beta.shape
    dbeta = dbeta.permute(0, 2, 3, 1).reshape(b, s, h)
    return unchunk(dk2), unchunk(dv), dbeta, unchunk(dg2), unchunk(da)

