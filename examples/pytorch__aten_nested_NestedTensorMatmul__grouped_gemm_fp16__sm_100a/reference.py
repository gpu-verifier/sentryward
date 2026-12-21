# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/nested/cuda/NestedTensorMatmul.cu#L52-L180
# Nested bmm: D_i = fp16(A_i @ B_i) with fp32 accumulation (alpha 1, beta 0).
import torch


def reference(A0, A1, A2, A3, B0, B1, B2, B3):
    return tuple(torch.matmul(a.float(), b.float()).half() for a, b in ((A0, B0), (A1, B1), (A2, B2), (A3, B3)))
