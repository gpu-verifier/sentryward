# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/TensorTopK.cu
# gatherTopK (largest): v* = the k-th largest value of the row; positions 0.. take the elements > v* in index order, then the
# first (k - count) elements == v* in index order; values and their indices are written there (ideal-real order).
# Written with supported ops (rank counts and prefix counts).
import torch


def reference(x):
    k = 8
    s, n = x.shape
    i = torch.arange(n, device=x.device)
    before = (i.view(1, n) < i.view(n, 1)).unsqueeze(0)          # [1, j, i]: i < j
    xj, xi = x.unsqueeze(2), x.unsqueeze(1)
    rank = torch.where(xi > xj, 1, 0).sum(dim=2) + torch.where((xi == xj) & before, 1, 0).sum(dim=2)
    kth = torch.where(rank == k - 1, x, 0).sum(dim=1, keepdim=True)
    g, e = x > kth, x == kth
    cg = torch.where(g, 1, 0).sum(dim=1, keepdim=True)
    pg = torch.where(g.unsqueeze(1) & before, 1, 0).sum(dim=2)
    pe = torch.where(e.unsqueeze(1) & before, 1, 0).sum(dim=2)
    pos = torch.where(g, pg, torch.where(e, cg + pe, n))
    p = torch.arange(k, device=x.device).view(1, k, 1)
    hit = pos.unsqueeze(1) == p
    values = torch.where(hit, x.unsqueeze(1), 0).sum(dim=2)
    indices = torch.where(hit, i.view(1, 1, n), 0).sum(dim=2)
    return values, indices
