# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/layernorm_kernels.cu#L13-L100
# (RMSNorm.forward_native in vllm/model_executor/layers/layernorm.py is the same operator: x * rsqrt(mean(x^2) + eps) * w)
"""vLLM rms_norm (bf16, 2-D, weight): out = x * rsqrt(mean(x^2) + eps) * w. Float arithmetic, one rounding to bf16 at
the end (the CUDA kernel's rounding: static_cast<scalar_t>(x * s_variance * w))."""
import torch


def reference(input, weight, epsilon):
    x = input.float()
    r = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + epsilon)
    return (x * r * weight.float()).to(torch.bfloat16)
