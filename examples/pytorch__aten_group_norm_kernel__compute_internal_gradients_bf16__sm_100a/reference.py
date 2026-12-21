# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/group_norm_kernel.cu
# ComputeInternalGradientsContiguousCUDAKernel: per (n, c), ds = sum_hw dY * X and db = sum_hw dY in float.
import torch


def reference(dY, X):
    dy = dY.float()
    return (dy * X.float()).sum(dim=-1), dy.sum(dim=-1)
