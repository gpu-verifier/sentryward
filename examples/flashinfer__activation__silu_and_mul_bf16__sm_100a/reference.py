# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/activation.cuh ; https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/jit/activation.py
"""FlashInfer act_and_mul_kernel<bf16, silu, 8>: out = silu(x) * y per token, x/y the two halves of the input row.

silu(v) = v / (1 + exp(-v)) in float (flashinfer/jit/activation.py silu_def_cu_str uses __expf);
the product is rounded once to bf16. Upstream test reference: torch.nn.functional.silu(x[..., :d]) * x[..., d:].
"""
import torch


def reference(input):
    d = input.shape[-1] // 2
    x = input[..., :d].float()
    y = input[..., d:].float()
    return (x / (1.0 + torch.exp(-x)) * y).to(input.dtype)
