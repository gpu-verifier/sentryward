# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/09-tma-gather-scatter.py
# test_matmul_fused_gather_scatter: out_ref[out_scatter_indx, :] = X[X_gather_indx, :] @ W (bf16, f32 accumulation).
# Written in pull form: row r of out takes row j of the product where scatter[j] == r
# (scatter is a permutation, so exactly one j).
import torch


def reference(X, W, gather, scatter):
    y = (X[gather.long()].float() @ W.float()).to(torch.bfloat16)
    m = scatter.shape[0]
    rows = torch.arange(m, device=X.device).view(m, 1)
    cols = torch.arange(m, device=X.device).view(1, m)
    inv = torch.where(scatter.view(1, m) == rows, cols, 0).sum(dim=1)
    return y[inv]
