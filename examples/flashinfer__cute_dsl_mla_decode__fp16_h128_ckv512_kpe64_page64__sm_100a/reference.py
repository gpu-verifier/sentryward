# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp16.py
"""FlashInfer cute_dsl_mla_decode (monolithic 2-CTA MLA decode, q_len 1, split_kv 1).

Per request b and head h: the KV rows are kv_cache[page_table[b, t // 64], t % 64] for t < cache_seqs[b] (= 512 here);
s[t] = softmax_scale * (q[b, 0, h, :576] . kv[t, :576]); o[b, 0, h] = output_scale * sum_t softmax(s)[t] kv[t, :512];
lse[b, 0, h] = log2(sum_t exp2(s[t] log2 e)) * lse_scale (lse_scale = 1/log2 e gives the natural-log LSE).
The kernel receives softmax_scale * log2(e) and works in base 2. Test reference: tests/attention/test_cute_dsl_mla_decode.py
(gather through the page table, (q_latent k_latent + q_rope k_rope) * softmax_scale, softmax, P @ latent).
"""
import math
import torch

LOG2E = math.log2(math.e)
DL, PS, L = 512, 64, 512


def reference(query, kv_cache, page_table, softmax_scale_log2, output_scale, lse_scale):
    b = query.shape[0]
    kv = kv_cache[page_table.long()].reshape(b, -1, kv_cache.shape[-1])[:, :L].float()    # [B, L, 576]
    q = query[:, 0].float()                                                                # [B, H, 576]
    s = torch.matmul(q, kv.transpose(1, 2)) * (softmax_scale_log2 / LOG2E)                  # [B, H, L]
    m = s.amax(dim=-1, keepdim=True)
    p = torch.exp(s - m)
    den = p.sum(dim=-1, keepdim=True)
    o = torch.matmul(p / den, kv[..., :DL]) * output_scale
    lse = (m[..., 0] + torch.log(den[..., 0])) * LOG2E * lse_scale
    return o.to(query.dtype).unsqueeze(1), lse.unsqueeze(1)
