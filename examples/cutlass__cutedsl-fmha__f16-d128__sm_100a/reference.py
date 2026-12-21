# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/attention/fmha/fmha.py
"""CuTe-DSL Blackwell FMHA forward, non-causal, no lse/sink: O = softmax(scale * Q K^T) V.

Q, K, V, O: [b, s, h_k, h_r, d] fp16 (h_r = 1 here). The kernel evaluates exp2(scale_softmax_log2 * q.k)
with a running max (cancels in ideal-real arithmetic) and scales the normalized output by scale_output.
"""
import torch


def reference(Q, K, V, scale_softmax_log2, scale_output):
    b, s_q, h_k, h_r, d = Q.shape
    s_k = K.shape[1]
    q = Q.float().permute(0, 2, 3, 1, 4).reshape(b, h_k, h_r * s_q, d)
    k = K.float().reshape(b, s_k, h_k, d).permute(0, 2, 1, 3)
    v = V.float().reshape(b, s_k, h_k, d).permute(0, 2, 1, 3)
    weight = torch.exp2((q @ k.transpose(-1, -2)) * scale_softmax_log2)
    out = (weight @ v) / weight.sum(dim=-1, keepdim=True) * scale_output
    out = out.reshape(b, h_k, h_r, s_q, d).permute(0, 3, 1, 2, 4)
    return out.to(torch.float16)
