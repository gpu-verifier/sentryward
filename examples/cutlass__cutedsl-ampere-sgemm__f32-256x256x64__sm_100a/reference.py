# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/ampere/kernel/dense_gemm/sgemm.py
# run(): ref = torch.einsum("mk,nk->mn", a, b) in f32; identity epilogue.
import torch


def reference(A, B):
    return A @ B.T
