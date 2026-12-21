# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tests/unittest/_torch/visual_gen/kernels/parallel_hw_agnostic/test_fused_dit_split_norm.py#L18-L27
"""TRT-LLM fused_dit_split_norm: full-dim RMSNorm of a [T, H*D] bf16 tensor with a full-dim weight, in place."""
import torch


def reference(q, weight, eps):
    x = q.float()
    var = x.pow(2).mean(-1, keepdim=True)
    return (x * torch.rsqrt(var + eps) * weight.float()).to(q.dtype)
