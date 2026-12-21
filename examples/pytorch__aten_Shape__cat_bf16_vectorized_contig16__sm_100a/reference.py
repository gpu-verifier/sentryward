# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Shape.cu
import torch


def reference(a, b):
    # torch.cat([a, b], dim=0)
    return torch.cat([a, b], dim=0)
