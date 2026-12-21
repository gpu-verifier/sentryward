# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/layer_norm_kernel.cu
import torch


def reference(dY, X, mean, rstd):
    # blockReduceGammaBetaBackwardsHelper (layer_norm_kernel.cu, !rms_norm): dg += dY * (X - mean) * rstd; db += dY,
    # summed over the M rows in float, stored bf16
    dy = dY.float()
    xhat = (X.float() - mean.unsqueeze(1)) * rstd.unsqueeze(1)
    return (dy * xhat).sum(dim=0).to(dY.dtype), dy.sum(dim=0).to(dY.dtype)
