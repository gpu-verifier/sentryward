# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/TriangularOps.cu#L38-L128
import torch

K = 0  # diagonal (torch.triu default); the kernel reads it from param 2


def reference(x):
    # triu: out[r, c] = x[r, c] if c - r >= k else 0
    r, c = x.shape
    rows = torch.arange(r, device=x.device).reshape(r, 1)
    cols = torch.arange(c, device=x.device).reshape(1, c)
    return torch.where(cols - rows >= K, x, torch.zeros_like(x))
