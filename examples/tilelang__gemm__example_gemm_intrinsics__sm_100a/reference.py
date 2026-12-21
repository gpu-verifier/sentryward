# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gemm/example_gemm_intrinsics.py
# tl_matmul: A (M, K), B (N, K) b_transposed=True; ref_program(A, B) = A @ B.T
"""C[M, N] = A[M, K] @ B[N, K]^T, accumulated in real arithmetic, rounded once to float16."""
import torch


def reference(A, B):
    return (A.float() @ B.float().T).to(torch.float16)
