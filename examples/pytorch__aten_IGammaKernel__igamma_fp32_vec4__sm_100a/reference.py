# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/IGammaKernel.cu
import torch


def reference(a, x):
    # CalcIgamma<float> (IGammaKernel.cu): regularized lower incomplete gamma P(a, x) = torch.special.gammainc
    return torch.special.gammainc(a, x)
