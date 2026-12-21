# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/tools/util/include/cutlass/util/reference/host/gemm_complex.h
"""CUTLASS complex<float> GEMM, D = alpha * A @ B^T + beta * C with alpha = 1 + 0i, beta = 0, no conjugation.

Tensors are [rows, cols, 2] float32 holding (re, im) pairs (interleaved complex storage).
"""
import torch


def reference(A, B):
    ar, ai, br, bi = A[..., 0], A[..., 1], B[..., 0], B[..., 1]
    re = ar @ br.T - ai @ bi.T
    im = ar @ bi.T + ai @ br.T
    return torch.stack([re, im], dim=-1)
