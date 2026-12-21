# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/DistanceKernel.cu
# cdist with p = 2: result[l, i, j] = sqrt(sum_k |x1[l, i, k] - x2[l, j, k]|^2) (dists::two: agg += diff * diff, finish sqrt).
import torch


def reference(x1, x2):
    d = (x1.unsqueeze(2) - x2.unsqueeze(1)).abs()
    return (d * d).sum(dim=-1).sqrt()
