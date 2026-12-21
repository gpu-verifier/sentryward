# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/layer_norm_kernel.cu
# (vectorized_layer_norm_kernel_impl, rms_norm = false) and aten/src/ATen/native/layer_norm.cpp (math_native_layer_norm).
import torch


def reference(X, gamma, beta, eps):
    # mean, biased variance over the last dim in float; rstd = rsqrt(var + eps); Y = gamma * ((x - mean) * rstd) + beta in
    # float, stored bf16; mean and rstd stored float [M]
    x = X.float()
    mean = x.mean(dim=-1, keepdim=True)
    d = x - mean
    var = (d * d).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    y = gamma.float() * (d * rstd) + beta.float()
    return y.to(X.dtype), mean.squeeze(-1), rstd.squeeze(-1)
