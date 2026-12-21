# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gemv/example_gemv.py
# naive_gemv (main() first kernel, N=K=1024, BLOCK_N=128, BLOCK_K=128): A (K,), B (N, K), C (N,) fp16, f32 accumulation;
# ref_program(A, B) = A @ B.T.
"""C[n] = fp16(sum_k A[k] * B[n, k])."""
import torch


def reference(A, B):
    return (B.float() @ A.float().reshape(-1, 1)).reshape(-1).to(torch.float16)
