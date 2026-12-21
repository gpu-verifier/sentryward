# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_alpha_beta_persistent.py
# compare() (L1990-L2028): ref = einsum("mkl,nkl->mnl", A, B) in f32; D = alpha * ref + beta * C in the f32 epilogue
# dtype, converted to the f16 D dtype. L = 1 here.
import torch


def reference(A, B, C, alpha, beta):
    ref = A.float() @ B.float().T
    return (alpha * ref + beta * C.float()).to(torch.float16)
