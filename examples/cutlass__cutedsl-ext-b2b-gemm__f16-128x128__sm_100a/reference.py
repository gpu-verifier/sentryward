# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/b2b_gemm.py
# B2BGemmKernel: D = epilogue(mma1_transform(A @ B0) @ B1) with A (M,K), B0 (128,K), B1 (N,128), D (M,N) (class docstring
# L50-L62; run() reference L626-L627: einsum mkl,nkl->mnl twice). The first accumulator (f32) is converted to the operand
# dtype f16 before the second MMA (L431-L433); identity transform and epilogue; one rounding of D to f16.
import torch


def reference(A, B0, B1):
    inter = (A.float() @ B0.float().T).to(torch.float16)
    return (inter.float() @ B1.float().T).to(torch.float16)
