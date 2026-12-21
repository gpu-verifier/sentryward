# Source: https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/tests/test_einsum.py#L21-L34
# (ref_d = c + torch.bmm(a.float(), b.float().mT).sum(0), c = d for fp32 output).
"""D_out[m, n] = D_in[m, n] + sum_s sum_k A[s, m, k] * B[s, n, k]."""
import torch


def reference(A, B, D):
    return D + torch.bmm(A.float(), B.float().transpose(1, 2)).sum(0)   # .mT -> transpose(1, 2)
