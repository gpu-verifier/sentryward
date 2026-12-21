# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/aws/gemm.py
# gemm: A (M, K), B (N, K), T.gemm(..., transpose_B=True); C bf16
"""C[M, N] = A[M, K] @ B[N, K]^T, accumulated in real arithmetic, rounded once to bfloat16."""
import torch


def reference(A, B):
    return (A.float() @ B.float().T).to(torch.bfloat16)
