# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/norm/layernorm.py (_layernorm_fwd, eps 1e-5)
"""mean = sum(x) / D; rstd = rsqrt(sum(x^2) / D - mean^2 + eps); Y = bf16((x - mean) * rstd * gamma + beta)."""
import torch


def reference(X, gamma, beta):
    x = X.float()
    d = x.shape[-1]
    mean = x.sum(-1) / d
    rstd = torch.rsqrt((x * x).sum(-1) / d - mean * mean + 1e-5)
    y = (x - mean[:, None]) * rstd[:, None] * gamma.float() + beta.float()
    return y.to(torch.bfloat16), mean, rstd
