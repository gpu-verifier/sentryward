# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/blocksparse_attention/example_tilelang_sparse_gqa_decode_varlen_indice.py (flashattn split kernel L20-L115, ref_program_torch)
"""Block-sparse GQA decode with block indices, split stage: batch 2, 32 query heads, 8 KV heads, max cache 2048,
dim 128, block 32, max_selected_blocks 13, num_split 8. Slot j of split s holds block index i = block_indices[b, hk, j]
(-1 = padding); a valid block contributes keys [32 i, 32 i + 32) below cache_seqlens[b].
glse = log2 of the split weight sum."""
import torch

def _split_attn(Q, K, V, sel, scale_log2):
    """sel [B, Hk, ns, S] bool: key positions each split attends to. Output_partial [B, H, ns, D] (zero when a
    split selects nothing, as the kernel leaves acc_o = 0) and glse [B, H, ns] = log2 of the weight sum (0 when empty;
    computed as ln / ln 2)."""
    B, H, D = Q.shape
    S, Hk = K.shape[1], K.shape[2]
    g = H // Hk
    q = Q.float().reshape(B, Hk, g, 1, D)
    k = K.float().permute(0, 2, 1, 3).reshape(B, Hk, 1, S, D)
    v = V.float().permute(0, 2, 1, 3).reshape(B, Hk, 1, S, D)
    w = torch.exp2((q @ k.transpose(-1, -2)) * scale_log2)                      # [B, Hk, g, 1, S]
    w = torch.where(sel.unsqueeze(2), w, torch.zeros_like(w))                   # [B, Hk, g, ns, S]
    total = w.sum(dim=-1, keepdim=True)
    safe = torch.where(total > 0, total, torch.ones_like(total))
    out = (w @ v) / safe                                                          # [B, Hk, g, ns, D]
    lse = torch.where(total > 0, torch.log(safe) / torch.log(torch.ones_like(safe) * 2.0), torch.zeros_like(safe))
    return out.reshape(B, H, sel.shape[2], D), lse.reshape(B, H, sel.shape[2])


def _split_slots(nb, ns, device):
    """slot j belongs to split s: blocks_per_split = nb // ns, the first nb % ns splits take one more."""
    per, rem = nb // ns, nb % ns
    s = torch.arange(ns, device=device).reshape(ns, 1)
    j = torch.arange(nb, device=device).reshape(1, nb)
    start = per * s + s.clamp(max=rem)
    count = per + (s < rem).to(s.dtype)
    return (j >= start) & (j < start + count)                                   # [ns, nb]


def reference(Q, K, V, block_indices, cache_seqlens, scale_log2):
    B, Hk, nb = block_indices.shape
    S, ns = K.shape[1], 8
    key = torch.arange(S, device=Q.device).reshape(1, 1, 1, S)
    blk = key // 32
    hit = (block_indices.unsqueeze(-1) == blk) & (block_indices.unsqueeze(-1) >= 0)            # [B, Hk, nb, S]
    slots = _split_slots(nb, ns, Q.device).reshape(1, 1, ns, nb, 1)
    sel = (hit.unsqueeze(2) & slots).to(torch.int32).sum(dim=3) > 0                            # [B, Hk, ns, S]
    sel = sel & (key < cache_seqlens.reshape(B, 1, 1, 1))
    return _split_attn(Q, K, V, sel, scale_log2)
