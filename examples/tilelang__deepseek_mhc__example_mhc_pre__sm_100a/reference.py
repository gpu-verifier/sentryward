# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_mhc/example_mhc_pre.py (mhc_pre_gemm_sqrsum_tilelang: the fused GEMM + square-sum stage of
# mhc_pre; mhc_pre_ref computes the same x @ fn^T and sum(x^2) in f32)
"""out[t, j] = sum_k x[t, k] fn[j, k]; sqrsum[t] = sum_k x[t, k]^2 (f32)."""
import torch


def reference(x, fn):
    xf = x.float()
    return xf @ fn.transpose(0, 1), (xf * xf).sum(dim=-1)
