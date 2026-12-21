# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/PointwiseOpsKernel.cu#L76-L92
import torch


VALUE = 0.5  # the test's value=0.5; the kernel reads it from the functor capture (param 1, float at byte 0)


def reference(x, t1, t2):
    # addcmul_cuda_kernel real path (PointwiseOpsKernel.cu L76-L90): pointwise_op_impl<float>(a, b, c, alpha, multiplies)
    # = float(a) + alpha * (float(b) * float(c)), stored fp16
    return (x.float() + VALUE * (t1.float() * t2.float())).to(x.dtype)
