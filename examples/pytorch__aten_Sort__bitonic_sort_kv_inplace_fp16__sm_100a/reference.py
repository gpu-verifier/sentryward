# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/SortUtils.cuh
# sort ascending along the last dim (values only). Written with supported ops: the element j of a row goes to position
# rank_j = #{k : x_k < x_j} + #{k < j : x_k == x_j}, so sorted[r] = sum_j where(rank_j == r, x_j, 0) (ideal-real values).
import torch


def reference(keys):
    s, n = keys.shape
    a = keys.unsqueeze(1)          # [s, 1, n]  x_k
    b = keys.unsqueeze(2)          # [s, n, 1]  x_j
    k = torch.arange(n, device=keys.device)
    before = (k.view(1, n) < k.view(n, 1)).unsqueeze(0)
    rank = torch.where(a < b, 1, 0).sum(dim=2) + torch.where((a == b) & before, 1, 0).sum(dim=2)   # [s, n]
    pos = k.view(1, n, 1)
    return torch.where(rank.unsqueeze(1) == pos, keys.unsqueeze(1), 0).sum(dim=2)
