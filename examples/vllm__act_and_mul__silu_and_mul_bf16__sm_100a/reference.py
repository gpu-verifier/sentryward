# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/activation_kernels.cu ; vllm/model_executor/layers/activation.py SiluAndMul.forward_native
"""vLLM silu_and_mul: out = silu(x) * y per token, x/y the two halves of each input row (computed in float, bf16 result)."""
import torch


def reference(input):
    d = input.shape[-1] // 2
    x = input[..., :d].float()
    y = input[..., d:].float()
    return (x / (1.0 + torch.exp(-x)) * y).to(input.dtype)
