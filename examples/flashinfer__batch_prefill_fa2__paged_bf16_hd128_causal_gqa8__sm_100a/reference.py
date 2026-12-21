# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/prefill.cuh
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/variants.cuh
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/attention/test_batch_prefill_kernels.py
"""Paged batch prefill (FA2), causal, DefaultAttention, kNone, bf16, NHD, GQA group 8; one request.

q [128, 32, 128]; k_cache, v_cache [8 pages, 16, 4 kv heads, 128]; kv_indices [8] page table (kv_indptr = 0, 8; last page 16).
qo_head h uses kv head h // 8. Causal mask (kv_len == qo_len): key j is kept iff j + qo_len <= i + kv_len.
    o[i, h] = sum_{j kept} 2^(s_ij) v[j] / sum_{j kept} 2^(s_ij),  s_ij = scale_log2 * <q[i,h], k[j]>
scale_log2 = float(double(sm_scale) * log2e_f32) as in DefaultAttention::sm_scale_log2 (as the corpus prefill reference).
Upstream test reference: single_prefill_with_kv_cache per request on the gathered pages.
"""
import struct

import torch


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


_LOG2E_F32 = _f32(1.44269504088896340736)


def reference(q, k_cache, v_cache, kv_indices, sm_scale):
    qo_len, heads, dim = q.shape
    pages, page_size, kv_heads, _ = k_cache.shape
    kv_len = pages * page_size
    group = heads // kv_heads
    scale_log2 = _f32(sm_scale * _LOG2E_F32)
    slots = torch.arange(page_size, device=q.device).reshape(1, page_size)
    rows = (kv_indices.long().reshape(pages, 1) * page_size + slots).reshape(-1)              # [kv_len]

    def gather(cache):
        return cache.reshape(pages * page_size, kv_heads, dim).index_select(0, rows).float()   # [j, kvh, d]

    key, value = gather(k_cache), gather(v_cache)
    query = q.float().permute(1, 0, 2).reshape(kv_heads, group, qo_len, dim)                  # [kvh, g, i, d]
    kt = key.permute(1, 2, 0).reshape(kv_heads, 1, dim, kv_len)                               # [kvh, 1, d, j]
    vv = value.permute(1, 0, 2).reshape(kv_heads, 1, kv_len, dim)                             # [kvh, 1, j, d]
    score = (query @ kt) * scale_log2                                                         # [kvh, g, i, j]
    row = torch.arange(qo_len, device=q.device).reshape(qo_len, 1)
    column = torch.arange(kv_len, device=q.device).reshape(1, kv_len)
    score = torch.where(column + qo_len <= row + kv_len, score, -float("inf"))
    weight = torch.exp2(score)
    out = (weight @ vv) / weight.sum(dim=-1, keepdim=True)
    return out.reshape(heads, qo_len, dim).permute(1, 0, 2).to(torch.bfloat16)
