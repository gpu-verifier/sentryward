# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/norm/layernorm.py
# (port of FlashInfer layernorm: y = (x - mean) / sqrt(var + eps) * gamma + beta, f32 math, bf16 output)
import torch


def reference(x, gamma, beta, eps):
    v = x.float()
    mean = v.mean(dim=-1, keepdim=True)
    d = v - mean
    var = (d * d).mean(dim=-1, keepdim=True)
    return (d * torch.rsqrt(var + eps) * gamma + beta).to(x.dtype)
