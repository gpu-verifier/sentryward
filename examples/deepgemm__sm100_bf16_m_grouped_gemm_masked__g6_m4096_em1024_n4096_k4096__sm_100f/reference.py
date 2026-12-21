# Source: https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/tests/generators.py#L446-L469
# (ref_d = einsum('gmk,gnk->gmn', a, b); the test compares d[valid_mask], valid_mask = row < masked_m[g]) and
# tests/test_bf16.py#L111-L139 (m_grouped_bf16_gemm_nt_masked). masked_m is the fixed shape array of the input.
"""D[g, :masked_m[g]] = bf16(A[g, :masked_m[g]] @ B[g]^T), fp32 accumulation; one output per group."""
import torch

MASKED = [1024, 768, 1280, 900, 1100, 1000]


def reference(A, B):
    return tuple((A[g, :m].float() @ B[g].float().T).to(torch.bfloat16) for g, m in enumerate(MASKED))
