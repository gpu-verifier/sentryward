# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute_ext/blackwell/grouped_gemm/grouped_gemm.py
# Per group g: D_g = einsum("mkl,nkl->mnl", A_g, B_g) (L1055), f32 accumulation, one rounding to f16. Groups (M,N,K):
# (512,256,256), (256,128,256) (argparse default problem_sizes_mnkl).
import torch


def reference(A0, A1, B0, B1):
    return ((A0.float() @ B0.float().T).to(torch.float16), (A1.float() @ B1.float().T).to(torch.float16))
