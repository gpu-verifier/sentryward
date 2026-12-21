# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ScatterGatherKernel.cu
# gather along dim 1: out[i, j] = x[i, idx[i, j]].
import torch


def reference(x, idx):
    return torch.gather(x, 1, idx)
