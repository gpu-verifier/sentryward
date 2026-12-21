# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_tma/tma_v2.py
# run_transpose (L519-L560): input (M, N) f16, output (N, M) f16 = input transposed.
import torch


def reference(src):
    return src.t().contiguous()
