# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/norm.cuh
"""FlashInfer RMSNormKernel<8, bf16> (norm.cuh L64-L143): per row, output = x * rsqrt(mean(x^2) + eps) * (weight_bias + w).

The sum of squares, the scale and the product are computed in float; the output is rounded once to bf16.
"""
import torch


def reference(input, weight, weight_bias, eps):
    x = input.float()
    rms_rcp = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return (x * rms_rcp * (weight_bias + weight.float())).to(input.dtype)
