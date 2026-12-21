# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/experimental/task_scheduling/blackwell/tutorial/07_group_pipeline_ts/02_merge_gemm.py
# run(): d0_ref = relu(einsum("mk,nk->mn", a.float(), b.float())).to(f16)
import torch


def reference(A, B):
    # relu written as clamp(min=0); kernel: cutlass.max(val, 0.0)
    return torch.clamp(A.float() @ B.float().T, min=0.0).to(torch.float16)
