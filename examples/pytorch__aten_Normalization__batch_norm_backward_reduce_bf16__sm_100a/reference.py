# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Normalization.cuh
# batch_norm_backward_reduce_kernel: per channel c, sum_dy = sum(dy), sum_dy_xmu = sum(dy * (x - mean)) over batch and
# spatial dims (float accumulation); grad_weight = sum_dy_xmu * invstd and grad_bias = sum_dy, stored in the weight dtype.
# The (batch, spatial) pair is flattened into one reduction axis of 4 * 256 elements per channel (same sum).
import torch


def reference(input, grad_output, mean, invstd):
    b, c, f = input.shape
    g = grad_output.float().permute(1, 0, 2).reshape(c, b * f)
    xmu = input.float().permute(1, 0, 2).reshape(c, b * f) - mean.view(-1, 1)
    sum_dy = g.sum(dim=1)
    sum_dy_xmu = (g * xmu).sum(dim=1)
    return sum_dy, sum_dy_xmu, (sum_dy_xmu * invstd).to(torch.bfloat16), sum_dy.to(torch.bfloat16)
