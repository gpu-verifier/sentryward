# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ReduceSumProdKernel.cu
import torch


def reference(x):
    # sum_functor (ReduceSumProdKernel.cu): float accumulation of a + b over dim 1, stored bf16
    return x.float().sum(dim=1).to(x.dtype)
