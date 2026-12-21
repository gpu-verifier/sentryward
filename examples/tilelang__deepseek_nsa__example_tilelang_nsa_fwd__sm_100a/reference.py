# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_nsa/example_tilelang_nsa_fwd.py (native_sparse_attention L13-L111; reference naive_nsa in examples/deepseek_nsa/reference.py, g_slc = 1)
"""NSA selected-block attention, causal: B 2, T 64, HQ 16, H 1, D 32, S 1, block 32, scale 0.1.
o[b,t,hq] = sum over keys s in the selected blocks with s <= t of w*v / sum w, w = exp2(scale_log2 * q.k),
scale_log2 = f32(0.1 * 1.44269504) = 0x3E13BB63 (the kernel's base-2 constant; the running maximum cancels)."""
import torch


def reference(Q, K, V, BlockIndices, scale_log2):
    # gather form (S = 1 selected block per token): keys p = 32 b + j with 0 <= 32 b <= t and p <= t
    B, T, HQ, D = Q.shape
    bs = 32
    blk = BlockIndices[:, :, 0, 0].long()                                   # [B, T]
    j = torch.arange(bs, device=Q.device).view(1, 1, bs)
    p = blk.unsqueeze(-1) * bs + j                                          # [B, T, 32]
    t = torch.arange(T, device=Q.device).view(1, T, 1)
    ok = (blk.unsqueeze(-1) >= 0) & (blk.unsqueeze(-1) * bs <= t) & (p <= t)
    bi = torch.arange(B, device=Q.device).view(B, 1, 1)
    pc = torch.clamp(p, 0, T - 1)
    k = K.float()[:, :, 0, :][bi, pc]                                       # [B, T, 32, D]
    v = V.float()[:, :, 0, :][bi, pc]
    s = (Q.float() @ k.transpose(-1, -2)) * scale_log2                      # [B, T, HQ, 32]
    w = torch.where(ok.unsqueeze(2), torch.exp2(s), torch.zeros_like(s))
    return ((w @ v) / w.sum(dim=-1, keepdim=True)).to(torch.float16)
