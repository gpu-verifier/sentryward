# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/experimental/task_scheduling/blackwell/tutorial/06_gemm_split_k_fp16_ts/01_gemm_split_k_fp16.py
# run_splitk_gemm: ref = einsum("mk,nk->mn", a.float(), b.float()).to(f16)
import torch


def reference(A, B):
    return (A.float() @ B.float().T).to(torch.float16)
