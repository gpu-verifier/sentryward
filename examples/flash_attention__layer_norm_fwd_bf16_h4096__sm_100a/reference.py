# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/csrc/layer_norm/ln_fwd_kernels.cuh#L20-L210
"""dropout_add_ln_fwd without residual / dropout / scales: LayerNorm over the last dimension in fp32.
mu = mean(x0), rs = rsqrt(sum((x0 - mu)^2) / cols + eps), z = bf16(gamma * (rs * (x0 - mu)) + beta).
"""
import torch


def reference(x0, gamma, beta):
    x = x0.float()
    cols = x.shape[-1]
    mu = x.sum(dim=-1) * (1.0 / cols)
    d = x - mu.unsqueeze(-1)
    m2 = (d * d).sum(dim=-1)
    rs = torch.rsqrt(m2 * (1.0 / cols) + 1e-05)
    z = gamma.float() * (rs.unsqueeze(-1) * d) + beta.float()
    return z.to(torch.bfloat16), mu, rs
