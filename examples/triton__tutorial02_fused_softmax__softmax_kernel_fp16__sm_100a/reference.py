# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/02-fused-softmax.py
"""Triton tutorial 02 softmax_kernel: row-wise softmax (row - max, exp, divide by the sum), fp16 in and out.

Under ideal-real semantics the max subtraction cancels; the kernel's fp16 intermediate (row - max) is the only rounding
the reference does not model, so it is written in float and rounded once (tutorial reference: torch.softmax(x, axis=1)).
"""
import torch


def reference(input):
    x = input.float()
    e = torch.exp(x - x.amax(dim=-1, keepdim=True))
    return (e / e.sum(dim=-1, keepdim=True)).to(input.dtype)
