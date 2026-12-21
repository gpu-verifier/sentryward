# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu
"""TRT-LLM deepseekV4QNormKernel<bf16, 512>: weightless RMS norm of each 512-wide q row.

scale = rsqrt(sum(x^2) / 512 + eps) in fp32; out = bf16(x * scale).
"""
import torch


def reference(q, eps):
    x = q.float()
    scale = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return (x * scale).to(q.dtype)
