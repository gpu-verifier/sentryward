# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ActivationSiluKernel.cu#L23-L36
import torch


def reference(x):
    # silu_kernel (ActivationSiluKernel.cu L30-L34): x / (1 + exp(-x)) in float opmath, stored bf16
    xf = x.float()
    return (xf / (1.0 + torch.exp(-xf))).to(x.dtype)
