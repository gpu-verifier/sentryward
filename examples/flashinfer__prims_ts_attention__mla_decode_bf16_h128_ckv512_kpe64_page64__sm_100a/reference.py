# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/attention/prims_ts/mla_decode.py
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/attention/test_attention_ts_mla_decode.py
"""PrimTS MLA decode (absorbed DeepSeek layout), bf16, 128 heads, q_len 1, page 64.

query [b, 1, 128, 576] = (q_latent 512 | q_rope 64); kv_cache [pages, 64, 576] = (ckv 512 | kpe 64); block_tables [b, 9];
every request has kv_len 513 (fixed by the input).
    out[b, 0, h] = output_scale * sum_n 2^(t_n) ckv_n / sum_n 2^(t_n),  t_n = scale_log2 * <query[b, 0, h], cache_n>
scale_log2 = f32(softmax_scale) * f32(log2 e), the kernel's runtime operand. Test reference: softmax(scale * q k^T) v in float.
"""
import torch


def reference(query, kv_cache, block_tables, scale_log2, output_scale):
    batch, _, heads, dim = query.shape
    pages, page_size, _ = kv_cache.shape
    ppr = block_tables.shape[1]
    kv_len, ckv = 513, 512
    slots = torch.arange(page_size, device=query.device).reshape(1, 1, page_size)
    rows = (block_tables.long().reshape(batch, ppr, 1) * page_size + slots).reshape(-1)
    cache = kv_cache.reshape(pages * page_size, dim).index_select(0, rows).float().reshape(batch, ppr * page_size, dim)
    q = query.float().reshape(batch, heads, dim)
    t = (q @ cache.transpose(-1, -2)) * scale_log2                         # [b, h, n]
    valid = (torch.arange(ppr * page_size, device=query.device) < kv_len).reshape(1, 1, -1)
    w = torch.where(valid, torch.exp2(t), 0.0)
    out = (w @ cache[..., :ckv]) / w.sum(dim=-1, keepdim=True) * output_scale
    return out.reshape(batch, 1, heads, ckv).to(torch.bfloat16)
