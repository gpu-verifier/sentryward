# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/BinaryRemainderKernel.cu#L44-L58
import torch


def reference(a, b):
    # remainder_kernel_cuda float path (BinaryRemainderKernel.cu L47-L56): m = fmod(a, b); if m != 0 and sign(m) != sign(b): m += b,
    # i.e. torch.remainder (Python floor modulo), documented as a - a.div(b, rounding_mode="floor") * b.
    # The documented definition is written out.
    return a - torch.floor_divide(a, b) * b
