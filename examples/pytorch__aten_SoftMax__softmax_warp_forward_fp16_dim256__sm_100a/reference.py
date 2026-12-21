# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/PersistentSoftmax.cuh
"""PyTorch softmax_warp_forward<Half, Half, float, 8, not log, not masked>: per row of 256 elements,
max-subtracted exp in float, divided by the sum, stored as fp16 (torch.softmax(x, dim=-1))."""
import torch


def reference(src):
    x = src.float()
    e = torch.exp(x - x.amax(dim=-1, keepdim=True))
    return (e / e.sum(dim=-1, keepdim=True)).to(src.dtype)
