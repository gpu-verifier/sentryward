# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/nested/cuda/NestedTensorTransformerFunctions.cu#L84-L115
# _nested_from_padded: the nested buffer is the concatenation of padded[b, :T_b, :] (row-major) over the batch.
import torch

T = [16, 12, 10, 8]


def reference(padded):
    return torch.cat([padded[b, :t, :].reshape(-1) for b, t in enumerate(T)], dim=0)
