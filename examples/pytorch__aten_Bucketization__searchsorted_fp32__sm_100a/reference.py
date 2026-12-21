# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Bucketization.cu
# searchsorted (right = False) on sorted boundaries: out = number of boundaries strictly less than x (lower_bound position),
# written as a count (equal to the binary-search result for sorted boundaries).
import torch


def reference(x, bd):
    return torch.where(bd.view(1, 1, -1) < x.unsqueeze(-1), 1, 0).sum(dim=-1)
