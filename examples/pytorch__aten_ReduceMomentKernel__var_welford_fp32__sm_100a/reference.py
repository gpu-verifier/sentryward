# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ReduceMomentKernel.cu
import torch


def reference(x):
    # WelfordOps::project (SharedReduceOps.h L125-L130): var = m2 / (n - correction), correction 1 (torch.var default)
    mean = x.mean(dim=1, keepdim=True)
    d = x - mean
    return (d * d).sum(dim=1) / (x.shape[1] - 1)
