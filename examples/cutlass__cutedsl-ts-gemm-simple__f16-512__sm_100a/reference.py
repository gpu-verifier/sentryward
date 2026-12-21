# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/experimental/task_scheduling/blackwell/tutorial/02_gemm_simple_ts/01_fp16_bf16_gemm_3.py
# run_dense_gemm_ws: expected = F.linear(a.float(), b.float(), None).to(f16) = A @ B^T in f32, one rounding.
import torch


def reference(A, B):
    return (A.float() @ B.float().T).to(torch.float16)
