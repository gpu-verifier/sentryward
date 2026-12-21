# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/cute_dsl/attention/gqa_decode_paged.py
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/attention/test_cute_dsl_decode.py
"""CuTe-DSL paged GQA decode, bf16, dense mask, no split reduction.

q, o [32, 1, 64, 128]; k_cache, v_cache [1024 pages, 32, 8 kv heads, 128]; page_table [1024] (request b owns logical pages
page_table[32b .. 32b+31], table_offsets = 32b, seqlens = 1024). qo head h uses kv head h // 8.
    o[b, 0, h] = scale_o * sum_n 2^(s_n) v_n / sum_n 2^(s_n),  s_n = scale_log2 * <q[b,0,h], k_n>
scale_log2 = f32(sm_scale) * 1.44269502 (the kernel's scale_s_log2_e, passed in); the running maximum cancels in ideal-real
arithmetic. Upstream test reference: softmax(sm_scale * q k^T) v per request.
"""
import torch


def reference(q, k_cache, v_cache, page_table, scale_log2, scale_o):
    batch, qlen, heads, dim = q.shape
    pages, page_size, kv_heads, _ = k_cache.shape
    per_req = pages // batch
    span = per_req * page_size
    group = heads // kv_heads
    slots = torch.arange(page_size, device=q.device).reshape(1, 1, page_size)
    rows = (page_table.long().reshape(batch, per_req, 1) * page_size + slots).reshape(-1)

    def gather(cache):
        flat = cache.reshape(pages * page_size, kv_heads, dim).index_select(0, rows)
        return flat.reshape(batch, span, kv_heads, dim).float().permute(0, 2, 1, 3)      # [b, kvh, n, d]

    key, value = gather(k_cache), gather(v_cache)
    query = q.float().reshape(batch, kv_heads, group, dim)
    score = (query @ key.transpose(-1, -2)) * scale_log2                                  # [b, kvh, g, n]
    weight = torch.exp2(score)
    out = (weight @ value) / weight.sum(dim=-1, keepdim=True) * scale_o
    return out.reshape(batch, 1, heads, dim).to(torch.bfloat16)
