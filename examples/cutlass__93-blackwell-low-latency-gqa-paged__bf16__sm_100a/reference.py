"""CUTLASS example 93 TGV low-latency GQA decode, paged KV cache (bf16, no sinks).

O[h, :] = sum_l softmax_l(q[h] . K[l, h // group] * scale_log2 in the exp2 domain) V[l, h // group, :] over the valid range
[start, seq_len), start = 0 when sliding_window_size == 0. Per-batch position l lives in physical page
page_table[l // Page_Size] at row l % Page_Size of the combined KV cache (num_pages, 2, Page_Size, kvH, dH): [:, 0] is K,
[:, 1] is V.

Sources (CUTLASS af951046cd9cac9301d8e3e90863fd8d7edc9fa9, examples/93_blackwell_low_latency_gqa/):
  tgv_gqa_paged.cuh:566-640 (combined KV layout, page table (kvL/Page_Size, BS)), :500-560 (seq_len, sliding window)
  tgv_gqa.cu:85-305 (reference_gqa), :545-600 (build_random_page_table, pack_combined_kv)
"""
import torch


def reference(q, kv, page_table, seq_len, scale_log2, sliding_window_size):
    pages, _, page_size, kv_heads, dim = kv.shape
    per_batch = pages                                   # BS = 1: kvL / Page_Size pages
    phys = page_table[:per_batch]
    k = kv[phys, 0].reshape(per_batch * page_size, kv_heads, dim)
    v = kv[phys, 1].reshape(per_batch * page_size, kv_heads, dim)
    kv_len = k.shape[0]
    heads = q.shape[0]
    group = heads // kv_heads
    position = torch.arange(kv_len, device=k.device)
    valid = position < seq_len
    if sliding_window_size != 0:
        valid = valid & (position >= (seq_len - sliding_window_size).clamp_min(0))
    score = q.float().reshape(kv_heads, group, dim) @ k.float().permute(1, 2, 0)   # [kvH, qHLocal, kvL]
    weight = torch.where(valid, torch.exp2(score * scale_log2), 0.0)
    out = (weight @ v.float().permute(1, 0, 2)) / weight.sum(dim=-1, keepdim=True)
    return out.reshape(heads, dim).to(torch.bfloat16)
