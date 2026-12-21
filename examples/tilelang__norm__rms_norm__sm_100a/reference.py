# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/norm/rms_norm.py (ref_program: x * rsqrt(mean(x^2) + 1e-12))
import torch


def reference(A):
    return A * torch.rsqrt((A * A).sum(-1, keepdim=True) / A.shape[-1] + 1e-12)
