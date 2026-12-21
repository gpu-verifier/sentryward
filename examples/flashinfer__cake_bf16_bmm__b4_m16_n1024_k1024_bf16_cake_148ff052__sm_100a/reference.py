# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/gemm/test_bmm_bf16.py
"""FlashInfer bmm_bf16 (Cake backend): out = torch.bmm(input, mat2), mat2 = B.transpose(-2, -1) where B is [b, n, k]."""
import torch


def reference(A, B):
    return torch.bmm(A.float(), B.float().transpose(-2, -1)).to(torch.bfloat16)
