# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/09-persistent-matmul.py
"""Triton tutorial 09 matmul_kernel_persistent: c = a @ b, fp16 inputs, f32 accumulator, fp16 output."""
import torch


def reference(a, b):
    return (a.float() @ b.float()).to(torch.float16)
