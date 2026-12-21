# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/grouped_gemm/example_grouped_gemm_fwd_ptr.py
# torch_grouped_gemm_ptr: out_g = a_g[:size_g] @ b_g; each group owns separate padded tensors A_g [max_M=256, K], B_g [K, N],
# C_g [max_M, N] passed through int64 pointer tables; batch sizes [64, 128, 256] (argparse default), K=N=1024 (v2), fp16, f32 accumulation;
# verify_outputs compares C_g[:size_g].
"""C_g[:size_g] = fp16(A_g[:size_g] @ B_g)."""
import torch

SIZES = [64, 128, 256]


def reference(A0, A1, A2, B0, B1, B2, fixed_batch_tile_offsets):
    # fixed_batch_tile_offsets: read-only table fixed by input.json (shape_arrays).
    return tuple((a[:n].float() @ b.float()).to(torch.float16) for a, b, n in zip((A0, A1, A2), (B0, B1, B2), SIZES))
