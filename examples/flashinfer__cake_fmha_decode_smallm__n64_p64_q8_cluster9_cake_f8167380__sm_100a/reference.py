# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/csrc/cake_fmha_decode_smallm/cake_fmha_decode_smallm_f8167380e9cf9cf665b5_kernel.cu
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/cake_fmha.py
"""Small-M (speculative) paged decode, bf16, head_dim 256, HND pages of 64, q_len 8, GQA group 8, one request.

Q [8 tokens, 8 heads, 256]; K, V [18 pages, 1 kv head, 64, 256]; block_tables [1, 18]; kv_len = 1100.
Key k is cache[block_tables[0, k // 64], 0, k % 64]. Query token t sees keys k <= kv_len - 8 + t (causal over the drafts).
    O[t, h] = sum_k 2^(s_k) V_k / sum_k 2^(s_k), s_k = softmax_scale_log2 * <Q[t, h], K_k>   (running max cancels)
"""
import torch


def reference(Q, K, V, block_tables, softmax_scale_log2):
    tokens, heads, dim = Q.shape
    pages, kv_heads, page_size, _ = K.shape
    ppr = block_tables.shape[1]
    kv_len = 1100
    span = ppr * page_size
    idx = block_tables.long().reshape(-1)
    key = K.index_select(0, idx)[:, 0].reshape(span, dim).float()
    value = V.index_select(0, idx)[:, 0].reshape(span, dim).float()
    score = (Q.float() @ key.T) * softmax_scale_log2                       # [t, h, k]
    t = torch.arange(tokens, device=Q.device).reshape(tokens, 1, 1)
    k = torch.arange(span, device=Q.device).reshape(1, 1, span)
    keep = k <= t + (kv_len - tokens)
    weight = torch.where(keep, torch.exp2(score), 0.0)
    out = (weight @ value) / weight.sum(dim=-1, keepdim=True)
    return out.to(torch.bfloat16)
