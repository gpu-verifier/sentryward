# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Indexing.cu
# index_select: out[i, :] = x[idx[i], :].
import torch


def reference(x, idx):
    return torch.index_select(x, 0, idx)
