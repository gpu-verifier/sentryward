# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/triton/kernels/sm_constraint_gemm.py
"""FlashInfer Triton gemm_kernel_persistent: c = alpha * (a @ b) + beta * c with an f32 accumulator and f32 epilogue,
stored as bf16 (tests/gemm/test_sm_constraint_gemm.py torch_gemm)."""
import torch


def reference(a, b, c, alpha, beta):
    return (alpha * (a.float() @ b.float()) + beta * c.float()).to(torch.bfloat16)
