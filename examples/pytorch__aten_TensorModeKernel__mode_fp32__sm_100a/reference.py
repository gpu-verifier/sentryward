# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/TensorModeKernel.cuh
# compute_mode: after an in-smem sort, the longest run of equal values wins; the max reduction keeps the first (smallest)
# value among runs of equal length; the index is the largest position of that value in the input row.
# Written with supported ops: count_j = #{k : x_k == x_j}; mode = min of x_j over count_j == max count; index = max j with
# x_j == mode (ideal-real values).
import torch


def reference(x):
    s, n = x.shape
    cnt = torch.where(x.unsqueeze(1) == x.unsqueeze(2), 1, 0).sum(dim=2)
    best = cnt.amax(dim=1, keepdim=True)
    xmax = x.amax(dim=1, keepdim=True)
    mode = torch.where(cnt == best, x, xmax).amin(dim=1, keepdim=True)
    j = torch.arange(n, device=x.device).view(1, n)
    index = torch.where(x == mode, j, 0).amax(dim=1)
    return mode.squeeze(1), index
