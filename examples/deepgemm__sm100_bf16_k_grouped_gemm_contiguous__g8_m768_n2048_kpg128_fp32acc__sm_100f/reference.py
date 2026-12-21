# Source: https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/tests/generators.py#L551-L590
# (ref_d[i] = a[start:end].float().T @ b[start:end].float() + c[i], c = d, fp32 out) and tests/test_bf16.py#L158-L180.
# Groups occupy consecutive aligned K ranges of a/b (host ks of the input's shape array).
"""D_out[g] = D_in[g] + A[k0_g:k1_g]^T @ B[k0_g:k1_g] (fp32)."""
import torch

KS = [256, 128, 256, 128, 128, 256, 256, 128]


def reference(A, B, D):
    outs, k0 = [], 0
    for g, k in enumerate(KS):
        outs.append(A[k0:k0 + k].float().T @ B[k0:k0 + k].float() + D[g])
        k0 += k
    return torch.stack(outs)
