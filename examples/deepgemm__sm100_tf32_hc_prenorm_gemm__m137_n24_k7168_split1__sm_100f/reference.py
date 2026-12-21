# Source: https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/tests/test_hyperconnection.py#L15-L38
# (ref_d = a.float() @ b.T with allow_tf32, ref_s = a.float().square().sum(-1); num_splits None).
"""D = A @ B^T (fp32 accumulate of bf16 A and fp32/TF32 B); sqr_sum[m] = sum_k A[m, k]^2."""
import torch


def reference(A, B):
    a = A.float()
    return a @ B.T, (a * a).sum(-1)
