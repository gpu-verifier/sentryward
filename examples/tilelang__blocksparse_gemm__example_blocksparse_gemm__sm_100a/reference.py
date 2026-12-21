# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/blocksparse_gemm/example_blocksparse_gemm.py
# ref_program: block (i, j) of C = fp16(sum over K blocks k with BlockMask[i, j, k] of A[i, k] @ B[k, j]),
# block 128 x 128 x 32, M=N=K=1024, BlockMask bool [8, 8, 32] (random mask, sparsity 0.5 in main()).
"""Masked block GEMM: C_ij = fp16(sum_k mask[i,j,k] ? A_ik @ B_kj : 0)."""
import torch

BM, BN, BK = 128, 128, 32


def reference(A, B, BlockMask):
    M, K = A.shape
    N = B.shape[1]
    a = A.float().reshape(M // BM, BM, K // BK, BK)
    b = B.float().reshape(K // BK, BK, N // BN, BN)
    rows = []
    for i in range(M // BM):
        cols = []
        for j in range(N // BN):
            keep = BlockMask[i, j].reshape(1, K // BK, 1)
            ai = torch.where(keep, a[i], 0.0).reshape(BM, K)
            cols.append(ai @ b[:, :, j, :].reshape(K, BN))
        rows.append(torch.cat(cols, 1))
    return torch.cat(rows, 0).to(torch.float16)
