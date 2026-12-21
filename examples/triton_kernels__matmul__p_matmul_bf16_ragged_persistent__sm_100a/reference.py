# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/triton_kernels/triton_kernels/matmul.py
"""triton_kernels ragged matmul (RAGGED_DIMENSION M) with bias: rows [off_e, off_e + size_e) of X use expert e,
Y = bf16(X_e @ W[e] + B[e]) with f32 accumulation (upstream matmul_torch with a_ragged_metadata). Slice sizes of the upstream test
(make_slice_sizes(10, 1000), seed 0)."""
import torch

SIZES = [88, 0, 221, 92, 99, 103, 103, 111, 73, 110]


def reference(X, W, B):
    x, w, b = X.float(), W.float(), B.float()
    parts, off = [], 0
    for e, s in enumerate(SIZES):
        if s:
            parts.append(x[off:off + s] @ w[e] + b[e])
        off += s
    return torch.cat(parts, dim=0).to(torch.bfloat16)
