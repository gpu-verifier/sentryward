# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gemm/example_gemm.py
# matmul (L5-L36): A (M, K), B (K, N), C fp16, accum f32; main(): ref_c = a @ b
"""C[M, N] = A[M, K] @ B[K, N], accumulated in real arithmetic, rounded once to float16."""
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.float16)
