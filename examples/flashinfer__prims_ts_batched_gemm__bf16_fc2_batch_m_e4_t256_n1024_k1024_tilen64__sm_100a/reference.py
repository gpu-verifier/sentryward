# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/prims_ts/batched_gemm/batched_gemm_run.py
# (reference_check: weights (num_experts, out_hidden, in_hidden), out = act @ W[expert]^T per routed row, bf16 output).
# Valid rows of tile e: rows [128e, 128e + 64) (balanced routing, 64 tokens per expert); expert = tile_idx[e].
import torch


def reference(A, B, tile_idx):
    tiles = A.shape[0] // 128
    a = A.float().reshape(tiles, 128, -1)[:, :64, :]               # [tiles, 64, K]
    w = B.float()[tile_idx.long()]                                 # [tiles, N, K]
    return torch.matmul(a, w.transpose(1, 2)).to(torch.bfloat16)   # [tiles, 64, N]
