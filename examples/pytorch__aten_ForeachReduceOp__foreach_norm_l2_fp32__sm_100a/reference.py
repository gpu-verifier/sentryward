# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ForeachReduceOp.cu
# LpNormFunctor (L2, first kernel of _foreach_norm): tensor t (one chunk) stores its sum of squares at
# partials[chunk_offsets[t]]; with injective offsets in [0, 3] for the 4 tensors, partials[j] is the sum of the tensor t with
# chunk_offsets[t] == j; a slot no tensor writes keeps its initial content (partials is at::empty storage).
import torch


def reference(x0, x1, x2, x3, chunk_offsets, partials):
    sums = [(x * x).reshape(-1).sum() for x in (x0, x1, x2, x3)]
    j = torch.arange(4, device=x0.device)
    out = partials
    for t in range(4):
        out = torch.where(chunk_offsets[t] == j, sums[t], out)
    return out
