# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/decode.cuh
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/variants.cuh
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/page.cuh
"""Paged batch decode, DefaultAttention (no mask/window/softcap/alibi), kNone, bf16, NHD, GQA group 8.

q [12, 32, 128]; k_cache, v_cache [84 pages, 16, 4 kv heads, 128]; kv_indices [84] page table.
Request b owns pages kv_indices[7b .. 7b+6] (fixed indptr = 7b), kv_len = 6*16 + last_page_len(1) = 97.
o[b, h] = sum_n 2^(s_n) v_n / sum_n 2^(s_n), s_n = scale_log2 * <q[b, h], k[b, n, h // 8]>,
scale_log2 = float(double(sm_scale) * log2e_f32) as in DefaultAttention::sm_scale_log2.
Upstream test reference: single_decode_with_kv_cache per request on the gathered pages.
"""
import struct

import torch


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


_LOG2E_F32 = _f32(1.44269504088896340736)


def reference(q, k_cache, v_cache, kv_indices, sm_scale):
    batch, heads, dim = q.shape
    pages, page_size, kv_heads, _ = k_cache.shape
    per_req = pages // batch
    kv_len = (per_req - 1) * page_size + 1
    group = heads // kv_heads
    scale_log2 = _f32(sm_scale * _LOG2E_F32)
    slots = torch.arange(page_size, device=q.device).reshape(1, 1, page_size)
    rows = (kv_indices.long().reshape(batch, per_req, 1) * page_size + slots).reshape(-1)   # [b * 112]
    span = per_req * page_size

    def gather(cache):
        flat = cache.reshape(pages * page_size, kv_heads, dim).index_select(0, rows)
        return flat.reshape(batch, span, kv_heads, dim).float().permute(0, 2, 1, 3)        # [b, kvh, n, d]

    key, value = gather(k_cache), gather(v_cache)
    query = q.float().reshape(batch, kv_heads, group, dim)
    score = (query @ key.transpose(-1, -2)) * scale_log2                                    # [b, kvh, g, n]
    valid = (torch.arange(span, device=q.device) < kv_len).reshape(1, 1, 1, span)
    weight = torch.where(valid, torch.exp2(score), 0.0)
    out = (weight @ value) / weight.sum(dim=-1, keepdim=True)
    return out.reshape(batch, heads, dim).to(torch.bfloat16)
