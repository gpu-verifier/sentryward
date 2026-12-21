# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/norm/qk_rmsnorm.py
"""TIRx port of flashinfer QKRMSNormKernel (variant rmsnorm, weight_bias 0): for each (batch, head) row of H elements,
y = x * rsqrt(sum(x^2) / H + eps) * w, in float, rounded once to bf16.
"""
import torch


def reference(x, weight, eps):
    v = x.float()
    rstd = torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + eps)
    return (v * rstd * weight.float()).to(x.dtype)
