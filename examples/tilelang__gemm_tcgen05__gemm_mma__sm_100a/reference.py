# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gemm_tcgen05/gemm_mma.py
# matmul: A (M, K), B (N, K), transpose_B=True; ref_c = a @ b.T
"""C[M, N] = A[M, K] @ B[N, K]^T, accumulated in real arithmetic, rounded once to float16."""
import torch


def reference(A, B):
    return (A.float() @ B.float().T).to(torch.float16)
