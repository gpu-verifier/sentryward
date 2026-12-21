# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/ufunc/add.h
import torch

ALPHA = 1.0  # torch.add default alpha; the kernel reads it from the functor (param 1 + 632)


def reference(a, b):
    # CUDAFunctor_add<Half>: ufunc::add(float(self), float(other), alpha) = self + alpha * other, stored fp16
    return (a.float() + ALPHA * b.float()).to(a.dtype)
