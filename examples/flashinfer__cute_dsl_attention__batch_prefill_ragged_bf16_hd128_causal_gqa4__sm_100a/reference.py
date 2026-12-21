# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/cute_dsl/attention/prefill.py
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/cute_dsl/attention/wrappers/batch_prefill.py
"""CuTe-DSL ragged batch prefill, causal, StandardAttention, bf16, GQA 32/8 (qo head h uses kv head h // 4).

q [2048, 32, 128], k, v [2048, 8, 128]: 4 requests of 512 tokens each (qo_indptr = kv_indptr = 0, 512, ...).
Within request b, query i attends keys j <= i (kv_len == qo_len, bottom-right aligned causal):
    o[i, h] = scale_output * sum_j 2^(scale_log2 <q_i, k_j>) v_j / sum_j 2^(scale_log2 <q_i, k_j>)
scale_log2 = log2(e) * sm_scale (the wrapper's scale_softmax_log2, passed in).
"""
import torch


def reference(q, k, v, scale_log2, scale_output):
    total, heads, dim = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    batch, seq = 4, total // 4
    query = q.float().reshape(batch, seq, kv_heads, group, dim).permute(0, 2, 3, 1, 4)   # [b, kvh, g, i, d]
    key = k.float().reshape(batch, seq, kv_heads, dim).permute(0, 2, 3, 1).unsqueeze(2)  # [b, kvh, 1, d, j]
    value = v.float().reshape(batch, seq, kv_heads, dim).permute(0, 2, 1, 3).unsqueeze(2)  # [b, kvh, 1, j, d]
    score = (query @ key) * scale_log2                                                   # [b, kvh, g, i, j]
    row = torch.arange(seq, device=q.device).reshape(seq, 1)
    column = torch.arange(seq, device=q.device).reshape(1, seq)
    score = torch.where(column <= row, score, -float("inf"))
    weight = torch.exp2(score)
    out = (weight @ value) / weight.sum(dim=-1, keepdim=True) * scale_output            # [b, kvh, g, i, d]
    return out.permute(0, 3, 1, 2, 4).reshape(total, heads, dim).to(torch.bfloat16)
