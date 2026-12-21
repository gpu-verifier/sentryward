# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ScanUtils.cuh
import torch


def reference(x):
    # cumsum along the innermost dim (CumsumKernel.cu -> scan_innermost_dim with std::plus, init 0):
    # out[r, j] = sum_{k <= j} x[r, k]. The inclusive scan is
    # written as a masked sum (same mathematical definition).
    r, c = x.shape
    j = torch.arange(c, device=x.device).reshape(1, c, 1)
    k = torch.arange(c, device=x.device).reshape(1, 1, c)
    return torch.where(k <= j, x.reshape(r, 1, c), 0.0).sum(dim=2)
