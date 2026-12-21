# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_mla/example_mla_decode_paged.py (mla_decode_tilelang main_no_split L134-L200, run_torch_mla L229-L255)
"""Paged MLA decode (num_split 1): batch 8, 128 query heads, 1 kv head, page 64, block_table [8, 20], per-sequence length
cache_seqlens[b]. O[b] = softmax over the first cache_seqlens[b] tokens of the sequence's pages (dim 512 + rope 64), with the
kernel's base-2 scale constant scale_log2 = f32(576**-0.5 * 1.44269504) (0x3D76384F)."""
import torch


def reference(Q, Q_pe, KV, K_pe, block_table, cache_seqlens, scale_log2):
    b, npages = block_table.shape
    page = 64
    tok = (block_table.long()[:, :, None] * page + torch.arange(page, device=block_table.device)[None, None, :]).reshape(b, npages * page)
    kv = KV[:, 0, :].float()[tok]            # [b, n, 512]
    kpe = K_pe[:, 0, :].float()[tok]         # [b, n, 64]
    s = Q.float() @ kv.transpose(1, 2) + Q_pe.float() @ kpe.transpose(1, 2)   # [b, h, n]
    valid = torch.arange(npages * page, device=block_table.device)[None, None, :] < cache_seqlens.long()[:, None, None]
    w = torch.where(valid, torch.exp2(s * scale_log2), torch.zeros_like(s))
    out = (w @ kv) / w.sum(dim=-1, keepdim=True)
    return out.to(torch.float16)
