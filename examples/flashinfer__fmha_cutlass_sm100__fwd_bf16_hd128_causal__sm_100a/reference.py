# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/blackwell/fmha_cutlass_sm100.cuh
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/blackwell/collective/fmha_fusion.hpp
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/attention/test_blackwell_fmha.py
"""Ragged (varlen) causal prefill, bf16, GQA 4: two requests of 512 tokens, qo_len == kv_len (bottom-right causal = top-left).

Q [1024, 32, 128], K, V [1024, 8, 128]; request r owns rows 512r .. 512r+511 of Q, K, V and O.
    O[t, h] = scale_output * sum_{k <= t} 2^(s_k) V[k, h // 4] / sum_{k <= t} 2^(s_k),  s_k = scale_log2 * <Q[t, h], K[k, h // 4]>
(the mainloop's exp2(scale_softmax_log2 * (s - max)); the running max cancels).
Test reference: attention_ref (softmax(q k^T * sm_scale) v, causal) per request.
"""
import torch


def reference(Q, K, V, scale_softmax_log2, scale_output):
    tokens, heads, dim = Q.shape
    kv_heads = K.shape[1]
    group = heads // kv_heads
    L = 512
    B = tokens // L
    q = Q.float().reshape(B, L, kv_heads, group, dim).permute(0, 2, 3, 1, 4)     # [b, kvh, g, t, d]
    k = K.float().reshape(B, L, kv_heads, 1, dim).permute(0, 2, 3, 1, 4)         # [b, kvh, 1, k, d]
    v = V.float().reshape(B, L, kv_heads, 1, dim).permute(0, 2, 3, 1, 4)
    score = (q @ k.transpose(-1, -2)) * scale_softmax_log2                      # [b, kvh, g, t, k]
    t = torch.arange(L, device=Q.device).reshape(L, 1)
    kk = torch.arange(L, device=Q.device).reshape(1, L)
    weight = torch.where(kk <= t, torch.exp2(score), 0.0)
    out = (weight @ v) / weight.sum(dim=-1, keepdim=True) * scale_output
    return out.permute(0, 3, 1, 2, 4).reshape(tokens, heads, dim).to(torch.bfloat16)
