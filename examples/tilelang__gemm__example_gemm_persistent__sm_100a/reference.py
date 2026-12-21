# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gemm/example_gemm_persistent.py
# matmul_persistent: A (M, K), B (K, N), C fp16; ref_program(A, B) = A @ B
"""C[M, N] = A[M, K] @ B[K, N], accumulated in real arithmetic, rounded once to float16."""
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.float16)
