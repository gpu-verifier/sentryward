# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/fusedAdaptiveLayerNormKernel.cu
"""TRT-LLM fused AdaLN (no LN affine): LayerNorm without weight, then y = xn * (1 + scale_msa) + shift_msa.

mean = sum(x) * invD, var = sum(x^2) * invD - mean^2 with invD = fp32(1/D) (as the kernel computes it), rstd = rsqrt(var + eps); fp32 math, bf16 out.
"""
import struct
import torch

_INV_D = struct.unpack("<f", struct.pack("<f", 1.0 / 5120))[0]   # invD = 1.0f / D, folded to an fp32 constant


def reference(x, scale_msa, shift_msa, eps):
    xf = x.float()
    mean = xf.sum(dim=-1, keepdim=True) * _INV_D
    var = (xf * xf).sum(dim=-1, keepdim=True) * _INV_D - mean * mean
    xn = (xf - mean) * torch.rsqrt(var + eps)
    return (xn * (1.0 + scale_msa) + shift_msa).to(torch.bfloat16)
