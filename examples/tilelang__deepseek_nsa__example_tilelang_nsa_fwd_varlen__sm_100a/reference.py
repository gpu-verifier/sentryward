# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_nsa/example_tilelang_nsa_fwd_varlen.py (parallel_nsa_fwd kernel L40-L160, naive reference in examples/deepseek_nsa/reference.py)
"""NSA selected-block attention, variable length: 2 packed sequences in 64 tokens, HQ 16, H 1, D 64, S 1, block 32, causal.
Token c is (n, t) = TokenIndices[c] with bos = Offsets[n] (upstream's token table: c = bos + t). For each of the
BlockCounts[t] selected blocks b = BlockIndices[c, 0, i] with 0 <= 32 b <= t, keys bos + 32 b + j with 32 b + j <= t are
attended; O = sum w v / sum w, w = exp2(scale_log2 * q.k), scale_log2 = f32(64**-0.5 * 1.44269504) = 0x3E38AA3B."""
import torch


def reference(Q, K, V, BlockIndices, BlockCounts, Offsets, TokenIndices, scale_log2):
    T = Q.shape[0]
    n = TokenIndices[:, 0].long()
    t = TokenIndices[:, 1].long().view(T, 1)
    bos = Offsets.long()[n].view(T, 1)
    blk = BlockIndices[:, 0, 0].long().view(T, 1)
    ns = BlockCounts.long()[TokenIndices[:, 1].long(), 0].view(T, 1)
    j = torch.arange(32, device=Q.device).view(1, 32)
    i_s = blk * 32
    ok = (ns >= 1) & (i_s >= 0) & (i_s <= t) & (i_s + j <= t)              # [T, 32]
    p = torch.clamp(bos + i_s + j, 0, T - 1)
    k = K.float()[:, 0, :][p]                                              # [T, 32, D]
    v = V.float()[:, 0, :][p]
    s = (Q.float() @ k.transpose(1, 2)) * scale_log2                       # [T, HQ, 32]
    w = torch.where(ok.unsqueeze(1), torch.exp2(s), torch.zeros_like(s))
    return ((w @ v) / w.sum(dim=-1, keepdim=True)).to(torch.float16)
