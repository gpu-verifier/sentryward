# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/grouped_gemm/grouped_gemm.py
"""CuTe DSL Blackwell grouped GEMM: per group C_g[m, n] = A_g[m, k] @ B_g[n, k]^T, fp16 in/out, f32 accumulation
(upstream reference: torch.einsum('mkl,nkl->mnl', a.float(), b.float()).to(c dtype))."""
import torch


def _group(a, b):
    return (a.float() @ b.float().T).to(torch.float16)


def reference(A0, A1, A2, A3, B0, B1, B2, B3, fixed_problem_sizes_mnkl, fixed_strides_abc):
    # fixed_*: read-only shape/stride tables fixed by input.json; not used by the computation.
    return (_group(A0, B0), _group(A1, B1), _group(A2, B2), _group(A3, B3))
