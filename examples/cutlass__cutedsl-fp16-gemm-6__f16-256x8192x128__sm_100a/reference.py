# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_6.py
# Reference (L969-L974): ref = einsum("mk,nk->mn", a, b_dequantized), compared in f16. This entry is the GEMM launch; its
# b_dequantized input is produced by the separate dequantize launch.
import torch


def reference(A, b_dequantized):
    return (A.float() @ b_dequantized.float().T).to(torch.float16)
