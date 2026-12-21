# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/IndexKernel.cu
# index_put_ (accumulate=False) with distinct indices: x[idx[j], :] = v[j, :]; rows not named keep x. Pull form.
import torch


def reference(x, v, idx):
    r = x.shape[0]
    rows = torch.arange(r, device=x.device).view(r, 1)
    m = idx.view(1, -1) == rows
    val = torch.where(m.unsqueeze(-1), v.unsqueeze(0), 0).sum(dim=1)
    hit = torch.where(m, 1, 0).sum(dim=1) > 0
    return torch.where(hit.unsqueeze(-1), val, x)
