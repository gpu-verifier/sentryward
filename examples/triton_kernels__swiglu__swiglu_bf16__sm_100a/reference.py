# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/triton_kernels/triton_kernels/swiglu_details/_swiglu.py
"""triton_kernels _swiglu (compute_swiglu): interleaved gelu/linear columns of A,
gelu = min(a_even, limit), linear = clamp(a_odd, -limit, limit), s = gelu / (1 + exp(-alpha * gelu)),
out = s * linear + s (fma), rounded once to bf16. Upstream reference: swiglu_torch.
"""
import torch


def reference(A, alpha, limit):
    rows, cols = A.shape
    pairs = A.float().reshape(rows, cols // 2, 2)
    gelu = pairs[..., 0].clamp(max=limit)
    linear = pairs[..., 1].clamp(min=-limit, max=limit)
    s = gelu / (1.0 + torch.exp(-alpha * gelu))
    return (s * linear + s).to(A.dtype)
