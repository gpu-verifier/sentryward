# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py
# run() reference (L2095): torch.bmm(a_f32, b_f32).to(c_dtype), a (l,m,k), b (l,k,n). B is stored K-major ([N, K]), so
# b = B^T here; f32 accumulation, one rounding to f16. L = 1.
import torch


def reference(A, B):
    return (A.float() @ B.float().T).to(torch.float16)
