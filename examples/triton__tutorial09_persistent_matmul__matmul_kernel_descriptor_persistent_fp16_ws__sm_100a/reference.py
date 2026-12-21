# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/09-persistent-matmul.py
"""Triton tutorial 09 matmul_kernel_descriptor_persistent: b is passed transposed (N, K); c = fp16(a @ b.T), f32 accumulation."""
import torch


def reference(a, b):
    return (a.float() @ b.float().T).to(torch.float16)
