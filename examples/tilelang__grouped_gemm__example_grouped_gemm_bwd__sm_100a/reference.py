# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/grouped_gemm/example_grouped_gemm_bwd.py
# grouped_gemm_bwd: C[g] = A[group rows]^T @ B[group rows] (dB of the grouped forward: A = activations [batch_sum, K=512],
# B = grad_output [batch_sum, N=1024]); batch sizes [64, 128]; fp16 out, f32 accumulation.
"""C[g] = fp16(A_g^T @ B_g)."""
import torch

SIZES = [64, 128]


def reference(A, B, fixed_batch_sizes, fixed_batch_offsets):
    # fixed_*: read-only tables fixed by input.json (shape_arrays); the grouping uses SIZES.
    outs, s = [], 0
    for n in SIZES:
        outs.append(A[s:s + n].float().T @ B[s:s + n].float())
        s += n
    return torch.stack(outs, 0).to(torch.float16)
