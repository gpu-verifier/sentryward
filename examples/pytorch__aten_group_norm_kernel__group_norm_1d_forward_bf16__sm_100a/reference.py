# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/group_norm_kernel.cu
# GroupNorm1dForward lambda: Y = (x - mean) * rstd * gamma + beta in float, stored bf16 (D = 1: one channel per group).
import torch


def reference(X, mean, rstd, gamma, beta):
    return ((X.float() - mean) * rstd * gamma.float() + beta.float()).to(X.dtype)
