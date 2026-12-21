# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/seer_attention/block_sparse_attn_tilelang.py (blocksparse_flashattn L35-L128, test reference L160-L170)
"""Causal block-sparse attention: batch 4, heads 2, seq 256, dim 64, block 64, BlockSparseMask int8 [4, 2, 4, 4].
Key s is visible to query t when BlockSparseMask[b, h, t // 64, s // 64] != 0 and s <= t (upstream: kron(block_mask) & tril).
O = sum w v / sum w with w = exp2(scale_log2 * q.k), scale_log2 = f32(64**-0.5 * 1.44269504) = 0x3E38AA3B."""
import torch


def reference(Q, K, V, BlockSparseMask, scale_log2):
    T = Q.shape[2]
    s = (Q.float() @ K.float().transpose(-1, -2)) * scale_log2           # [B, H, T, T]
    pos = torch.arange(T, device=Q.device)
    blk = pos // 64
    m = BlockSparseMask[:, :, blk, :][:, :, :, blk] != 0                  # [B, H, T, T]
    allowed = m & (pos.view(T, 1) >= pos.view(1, T))
    w = torch.where(allowed, torch.exp2(s), torch.zeros_like(s))
    return ((w @ V.float()) / w.sum(dim=-1, keepdim=True)).to(torch.float16)
