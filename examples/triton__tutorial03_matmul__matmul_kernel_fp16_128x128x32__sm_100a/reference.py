# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/03-matrix-multiplication.py
"""Triton tutorial 03 matmul_kernel (no activation): c = fp16(a @ b), f32 accumulation. Tutorial check: torch.matmul(a, b)."""
import torch


def reference(a, b):
    return (a.float() @ b.float()).to(torch.float16)
