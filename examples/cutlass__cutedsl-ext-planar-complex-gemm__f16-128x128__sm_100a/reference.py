# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/planar_complex_gemm.py
# Module docstring and run() reference (L591-L596): D_real = A_real @ B_real - A_imag @ B_imag, D_imag = A_real @ B_imag +
# A_imag @ B_real (einsum mkl,nkl->mnl), f32 accumulation, converted once to f16. L = 1.
import torch


def reference(A_real, A_imag, B_real, B_imag):
    ar, ai, br, bi = A_real.float(), A_imag.float(), B_real.float(), B_imag.float()
    d_real = ar @ br.T - ai @ bi.T
    d_imag = ar @ bi.T + ai @ br.T
    return d_real.to(torch.float16), d_imag.to(torch.float16)
