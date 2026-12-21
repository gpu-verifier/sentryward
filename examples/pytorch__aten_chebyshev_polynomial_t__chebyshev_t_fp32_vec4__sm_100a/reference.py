# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/chebyshev_polynomial_t.cu
import torch


def reference(x, n):
    # chebyshev_polynomial_t_forward (Math.cuh) through chebyshev_polynomial_t_kernel_cuda: T_n(x), n a tensor
    return torch.special.chebyshev_polynomial_t(x, n)
