# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/05-layer-norm.py
"""Triton tutorial 05 _layer_norm_fwd_fused: per row mean, biased variance, rstd = 1/sqrt(var + eps);
Y = (x - mean) * rstd * w + b (w, b loaded as fp16 and promoted), Mean and Rstd stored in float.
"""
import torch


def reference(X, W, B, eps):
    x = X.float()
    mean = x.mean(dim=-1)
    centered = x - mean.unsqueeze(-1)
    var = (centered * centered).mean(dim=-1)
    rstd = 1.0 / torch.sqrt(var + eps)
    y = centered * rstd.unsqueeze(-1) * W.float() + B.float()
    return y.to(X.dtype), mean, rstd
