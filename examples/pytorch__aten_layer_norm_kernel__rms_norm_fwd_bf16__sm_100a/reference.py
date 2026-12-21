# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/layer_norm_kernel.cu
import torch


def reference(X, gamma, eps):
    # vectorized_layer_norm_kernel_impl with rms_norm = true: sigma2 = sum(x^2) / N, rstd = rsqrt(sigma2 + eps),
    # Y = gamma * (rstd * x) in float, stored bf16; rstd stored float [M] (same as layer_norm.cpp rms_norm composite)
    x = X.float()
    rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return (gamma.float() * (rstd * x)).to(X.dtype), rstd.squeeze(-1)
