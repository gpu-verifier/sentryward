# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/BinaryMulKernel.cu
import torch


def reference(a, b):
    # BinaryFunctor<bf16, bf16, bf16, MulFunctor<float>> (BinaryMulKernel.cu, BinaryInternal.h): float(a) * float(b), stored bf16
    return (a.float() * b.float()).to(a.dtype)
