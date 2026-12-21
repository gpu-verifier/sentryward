# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/ampere/kernel/attention/flash_attention_v2.py
# run(): ref_o = scaled_dot_product_attention(q, k, v, scale=softmax_scale, is_causal=False) on (b, h, s, d) views.
# softmax(scale * s) is written as exp2(s * softmax_scale_log2) / row sum (softmax_scale_log2 = scale * log2(e), the
# kernel parameter); the running max of the kernel cancels in ideal-real arithmetic. f32, one rounding to bf16.
import torch


def reference(Q, K, V, softmax_scale_log2):
    q = Q.float().permute(0, 2, 1, 3)
    k = K.float().permute(0, 2, 1, 3)
    v = V.float().permute(0, 2, 1, 3)
    weight = torch.exp2((q @ k.transpose(-1, -2)) * softmax_scale_log2)
    out = (weight @ v) / weight.sum(dim=-1, keepdim=True)
    return out.permute(0, 2, 1, 3).to(torch.bfloat16)
