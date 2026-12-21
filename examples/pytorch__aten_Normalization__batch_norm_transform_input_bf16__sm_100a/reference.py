# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Normalization.cuh
# batch_norm_transform_input_kernel<train = true>: y = gamma * (x - mean) * invstd + beta in float, stored bf16.
import torch


def reference(input, mean, invstd, weight, bias):
    x = input.float()
    v = lambda t: t.float().view(1, -1, 1)
    return (v(weight) * (x - v(mean)) * v(invstd) + v(bias)).to(input.dtype)
