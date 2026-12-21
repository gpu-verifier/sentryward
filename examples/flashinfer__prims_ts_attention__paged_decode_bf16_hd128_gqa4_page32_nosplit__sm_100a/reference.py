# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/attention/prims_ts/decode.py
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/attention/test_prims_ts_decode_backend.py
"""PrimTS paged decode, dense mask, q_len 1, GQA 32/8, bf16, NHD paged cache, page 32.

q [8, 32, 128]; k_cache, v_cache [128 pages, 32, 8, 128]; block_table [8, 16] (page ids); every request has kv_len 512 = 16 pages.
    out[b, h] = output_scale * sum_n 2^(t_n) v[b, n] / sum_n 2^(t_n),  t_n = scale_log2 * <q[b, h], k[b, n, h // 4]>
scale_log2 = f32(softmax_scale) * f32(log2 e) is the kernel's runtime operand (host multiplies by log2 e).
"""
import torch


def reference(q, k_cache, v_cache, block_table, scale_log2, output_scale):
    batch, heads, dim = q.shape
    pages, page_size, kv_heads, _ = k_cache.shape
    ppr = block_table.shape[1]
    group = heads // kv_heads
    slots = torch.arange(page_size, device=q.device).reshape(1, 1, page_size)
    rows = (block_table.long().reshape(batch, ppr, 1) * page_size + slots).reshape(-1)

    def gather(cache):
        flat = cache.reshape(pages * page_size, kv_heads, dim).index_select(0, rows)
        return flat.reshape(batch, ppr * page_size, kv_heads, dim).float().permute(0, 2, 1, 3)   # [b, kvh, n, d]

    key, value = gather(k_cache), gather(v_cache)
    query = q.float().reshape(batch, kv_heads, group, dim)
    t = (query @ key.transpose(-1, -2)) * scale_log2
    w = torch.exp2(t)
    out = (w @ value) / w.sum(dim=-1, keepdim=True) * output_scale
    return out.reshape(batch, heads, dim).to(torch.bfloat16)
