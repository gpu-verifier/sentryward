# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/dense_gemm_ptr_array.py
# compare() (einsum "mkl,nkl->mnl" per batch, converted to the D dtype f16); one batch (L = 1), A (M,K), B (N,K).
import torch


def reference(A0, B0):
    return (A0.float() @ B0.float().T).to(torch.float16)
