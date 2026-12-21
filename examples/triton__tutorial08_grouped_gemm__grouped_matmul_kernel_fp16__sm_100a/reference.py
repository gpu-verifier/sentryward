# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/08-grouped-gemm.py
"""Triton tutorial 08 grouped_matmul_kernel: C_g = fp16(A_g @ B_g) for 4 groups, f32 accumulation (tutorial: torch.matmul per group)."""
import torch


def reference(A0, A1, A2, A3, B0, B1, B2, B3):
    return tuple((a.float() @ b.float()).to(torch.float16) for a, b in ((A0, B0), (A1, B1), (A2, B2), (A3, B3)))
