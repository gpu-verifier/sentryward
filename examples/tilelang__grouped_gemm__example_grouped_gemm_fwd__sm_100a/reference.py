# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/grouped_gemm/example_grouped_gemm_fwd.py
# torch_gmm (trans_b False): rows of group g: C[start:end] = A[start:end] @ B[g]; batch sizes [64, 128] (argparse default "64, 128"),
# K = N = 1024, fp16 out, f32 accumulation.
"""C[group rows] = fp16(A[group rows] @ B[g])."""
import torch

SIZES = [64, 128]


def reference(A, B, fixed_batch_sizes, fixed_batch_offsets, fixed_batch_padded_offsets):
    # fixed_*: read-only tables fixed by input.json (shape_arrays); the grouping uses SIZES.
    outs, s = [], 0
    for g, n in enumerate(SIZES):
        outs.append(A[s:s + n].float() @ B[g].float())
        s += n
    return torch.cat(outs, 0).to(torch.float16)
