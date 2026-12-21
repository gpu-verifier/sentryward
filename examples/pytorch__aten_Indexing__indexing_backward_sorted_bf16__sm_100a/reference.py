# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Indexing.cu
# indexing_backward_kernel (accumulate): every position j adds v[orig_indices[j], :] into row sorted_indices[j] of x;
# rows not indexed keep x. Pull form over the 128 positions.
import torch


def reference(x, v, sorted_indices, orig_indices):
    r = x.shape[0]
    rows = torch.arange(r, device=x.device).view(r, 1)
    m = sorted_indices.view(1, -1) == rows
    vals = torch.index_select(v, 0, orig_indices).float()
    add = torch.where(m.unsqueeze(-1), vals.unsqueeze(0), 0.0).sum(dim=1)
    return (x.float() + add).to(x.dtype)
