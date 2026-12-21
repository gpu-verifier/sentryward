# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/deepgemm/tf32_hc_prenorm_gemm.py
# (prepare_data: reference_d = a.float() @ b.T, reference_sqr = a.float().square().sum(-1); _final_outputs sums the per-split
# partials; DeepGEMM @ 559d79fb tests/test_hyperconnection.py). Per split s (K range [256 s, 256 s + 256)):
"""D[s] = A[:, Ks] @ B[:, Ks]^T (fp32 accumulate of bf16 A and fp32/TF32 B); sqr_sum[s, m] = sum_{k in Ks} A[m, k]^2."""
import torch

SPLITS = 64


def reference(A, B):
    a = A.float()
    M, K = a.shape
    kc = K // SPLITS
    d = torch.stack([a[:, s * kc:(s + 1) * kc] @ B[:, s * kc:(s + 1) * kc].T for s in range(SPLITS)])
    sq = torch.stack([(a[:, s * kc:(s + 1) * kc] * a[:, s * kc:(s + 1) * kc]).sum(-1) for s in range(SPLITS)])
    return d, sq
