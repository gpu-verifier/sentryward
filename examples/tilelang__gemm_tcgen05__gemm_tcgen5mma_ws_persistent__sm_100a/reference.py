# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gemm_tcgen05/gemm_tcgen5mma_ws_persistent.py
# gemm_persistent_2cta: A [M, K], B [K, N], C bf16; ref_c = (a.float() @ b.float()).to(bfloat16)
"""C[M, N] = A[M, K] @ B[K, N], accumulated in real arithmetic, rounded once to bfloat16."""
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.bfloat16)
