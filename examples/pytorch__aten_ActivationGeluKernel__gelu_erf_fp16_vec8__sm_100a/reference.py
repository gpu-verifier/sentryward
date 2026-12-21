# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ActivationGeluKernel.cu#L34-L39
import torch


def reference(x):
    # GeluCUDAKernelImpl, approximate='none' (ActivationGeluKernel.cu L34-L39): x * 0.5 * (1 + erf(x * M_SQRT1_2)) in float, stored fp16
    xf = x.float()
    return (xf * 0.5 * (1.0 + torch.erf(xf * 0.7071067811865476))).to(x.dtype)
