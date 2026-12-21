# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/SoftMax.cu
import torch


def reference(x):
    # SoftMaxForwardEpilogue (SoftMax.cu L66-L77): exp(x - max) / sum(exp(x - max)) over dim 1, float accumulation, stored fp16
    xf = x.float()
    e = torch.exp(xf - xf.amax(dim=1, keepdim=True))
    return (e / e.sum(dim=1, keepdim=True)).to(x.dtype)
