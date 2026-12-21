# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/gemm/gemm_base.py
# mm_bf16(a, b): out = a @ b with b = W.T (W stored [N, K]); fp32 accumulation, bf16 output.
import torch


def reference(X, W):
    return (X.float() @ W.float().T).to(torch.bfloat16)
