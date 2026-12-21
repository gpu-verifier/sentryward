# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp
"""CUTLASS 3.x SM100 GEMM, D = alpha * A @ B^T + beta * C with alpha = 1, beta = 0 (input JSON; C not read).

A is [M, K], B is [N, K] (logical), D is [M, N]; ideal-real product (upstream reference: cutlass::reference::host::Gemm3x).
"""
import torch


def reference(A, B):
    return A.float() @ B.float().T
