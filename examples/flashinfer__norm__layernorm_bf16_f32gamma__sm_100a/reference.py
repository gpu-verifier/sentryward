# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/norm.cuh
"""FlashInfer layernorm (generalLayerNorm, non-quant path): per row, two-pass mean/variance in float,
out = bf16((x - mean) * rsqrt(var + eps) * gamma + beta). Test reference (tests/utils/test_norm.py test_layernorm):
F.layer_norm(x.float(), (hidden,), gamma, beta, eps).to(bf16).
"""
import torch


def reference(input, gamma, beta, eps):
    x = input.float()
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) * (x - mean)).mean(dim=-1, keepdim=True)
    return ((x - mean) * torch.rsqrt(var + eps) * gamma + beta).to(input.dtype)
