# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/rmsnorm/rmsnorm.py
# rmsnorm_ref (L626-L637): y = x / sqrt(mean(x^2) + eps) * weight, computed in float32, rounded once to the input dtype.
import torch


def reference(x, w, eps):
    x_f32 = x.float()
    rms = torch.sqrt(torch.mean(x_f32 ** 2, dim=-1, keepdim=True) + eps)
    return (x_f32 / rms * w.float()).to(x.dtype)
