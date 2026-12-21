# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ScatterGatherKernel.cu
# scatter_ along dim 1 (no reduction): x[i, idx[i, j]] = src[i, j]; positions not named by idx keep x. Written as a pull
# over the 64 candidates of each row (valid for the scenario's distinct indices per row).
import torch


def reference(x, src, idx):
    r, d = x.shape
    cols = torch.arange(d, device=x.device).view(1, d, 1)
    m = idx.view(r, 1, -1) == cols
    val = torch.where(m, src.view(r, 1, -1), 0).sum(dim=-1)
    hit = torch.where(m, 1, 0).sum(dim=-1) > 0
    return torch.where(hit, val, x)
