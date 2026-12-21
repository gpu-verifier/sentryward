# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/triton_kernels/triton_kernels/topk_details/_topk_backward.py
"""triton_kernels _topk_backward with APPLY_SOFTMAX: for each row r with top-k indices e_j = y_indx[r, j],
y = softmax(x[r, e]) (recomputed), s = sum_j y_j * dy_j, dx[r, :] = 0 and dx[r, e_j] = y_j * (dy_j - s).

y_indx is int16; it is bound as little-endian byte pairs.
The scatter is written as a masked sum over j, equal to the kernel's stores when the indices of a row are distinct
(the forward top-k contract).
"""
import torch


def reference(Yi, DY, X):
    b = Yi.to(torch.int64)
    idx = b[..., 0] + 256 * b[..., 1]
    idx = torch.where(idx >= 32768, idx - 65536, idx)
    x = X.float().gather(1, idx)
    e = torch.exp(x - x.amax(dim=-1, keepdim=True))
    y = e / e.sum(dim=-1, keepdim=True)
    dy = DY.float()
    s = (y * dy).sum(dim=-1, keepdim=True)
    val = y * (dy - s)
    column = torch.arange(X.shape[1], device=X.device)
    hit = idx.unsqueeze(-1) == column
    dx = torch.where(hit, val.unsqueeze(-1), 0.0).sum(dim=1)
    return dx.to(X.dtype)
