# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/sparse/cuda/SparseCsrTensorMath.cu#L53-L66
# For sorted COO row indices, crow[i] = number of entries whose row is < i (i = 0 .. size), i.e. torch.searchsorted(rows, i).
import torch


def reference(rows, size):
    r = torch.arange(size + 1, dtype=torch.int32, device=rows.device)
    return (rows.unsqueeze(0) < r.unsqueeze(1)).to(torch.int32).sum(dim=1).to(torch.int32)
