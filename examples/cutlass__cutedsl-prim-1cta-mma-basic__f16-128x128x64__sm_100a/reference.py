# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/experimental/primitives/tcgen05/1cta_mma_basic.py
# Upstream reference: torch.einsum("mk,nk->mn", a.float(), b.float()).to(f16); f32 accumulation, one rounding.
import torch


def reference(A, B):
    # einsum("mk,nk->mn") written as A @ B^T
    return (A.float() @ B.float().T).to(torch.float16)
