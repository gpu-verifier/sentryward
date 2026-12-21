# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/minference/example_vertical_slash_sparse_attn.py (_tl_vs_sparse_flashattn vs_sparse_flashattn_ws L75-L300)
"""Vertical-slash sparse attention (MInference), batch 1, heads 1, seq 4096, dim 64, query blocks of 64.
For query block qb: slash keys p = BlockOffset[qb, j] + i (j < BlockCount[qb], i < 64) visible to row t when t >= p, plus
vertical keys ColumnIndex[qb, j] (j < ColumnCount[qb]); O = sum w v / sum w over both key lists,
w = exp2(scale_log2 * q.k), scale_log2 = f32(64**-0.5 * 1.44269504) = 0x3E38AA3B."""
import torch


def reference(Q, K, V, BlockCount, BlockOffset, ColumnCount, ColumnIndex, scale_log2):
    T, D = Q.shape[2], Q.shape[3]
    nb = T // 64
    q = Q.float()[0, 0].view(nb, 64, D)
    k = K.float()[0, 0]
    v = V.float()[0, 0]
    rows = torch.arange(T, device=Q.device).view(nb, 64, 1)
    # slash blocks
    off = BlockOffset[0, 0].long()                                      # [nb, S]
    S = off.shape[1]
    p = (off.unsqueeze(-1) + torch.arange(64, device=Q.device).view(1, 1, 64)).reshape(nb, S * 64)
    jv = ((torch.arange(S * 64, device=Q.device) // 64).view(1, 1, S * 64) < BlockCount[0, 0].long().view(nb, 1, 1))
    ks, vs = k[p], v[p]                                                 # [nb, S*64, D]
    ss = (q @ ks.transpose(1, 2)) * scale_log2                          # [nb, 64, S*64]
    ws = torch.where(jv & (rows >= p.unsqueeze(1)), torch.exp2(ss), torch.zeros_like(ss))
    # vertical columns
    ci = ColumnIndex[0, 0].long()                                       # [nb, Vn]
    Vn = ci.shape[1]
    cv = (torch.arange(Vn, device=Q.device).view(1, 1, Vn) < ColumnCount[0, 0].long().view(nb, 1, 1))
    kc, vc = k[ci], v[ci]
    sc = (q @ kc.transpose(1, 2)) * scale_log2
    wc = torch.where(cv, torch.exp2(sc), torch.zeros_like(sc))
    o = (ws @ vs + wc @ vc) / (ws.sum(dim=-1, keepdim=True) + wc.sum(dim=-1, keepdim=True))
    return o.reshape(1, 1, T, D).to(torch.float16)
