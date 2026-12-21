# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/triton_kernels/triton_kernels/topk.py
"""triton_kernels topk forward with apply_softmax: per row the 4 largest logits in descending order, softmax over them in f32,
stored as bf16 (upstream topk_torch: torch.topk then softmax). Only the values are compared (indices depend on the tie-break).

torch.topk is not capturable as a functional operator, so the sorted top-k values are written with the equivalent order-statistic
form: the k-th largest value of a row is the largest x_j with #{i : x_i >= x_j} >= k (exact, ties included)."""
import torch


def reference(X):
    x = X.float()
    count = (x.unsqueeze(1) >= x.unsqueeze(2)).to(torch.int32).sum(dim=2)    # count[r, j] = #{i : x[r, i] >= x[r, j]}
    vals = [torch.where(count >= k, x, float("-inf")).amax(dim=1) for k in range(1, 5)]
    v = torch.stack(vals, dim=1)
    e = torch.exp(v - v.amax(dim=1, keepdim=True))                           # softmax written out (aten.softmax not capturable)
    return (e / e.sum(dim=1, keepdim=True)).to(torch.bfloat16)
