# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tests/unittest/_torch/modules/test_group_rmn_norm.py
# Kernel: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/groupRmsNormKernels/groupRmsNormKernels.cu#L573-L641
"""TRT-LLM group_rms_norm: independent RMSNorm of each input [B, D_i] with its weight (weight_bias 0), fp32 math."""
import torch


def _rms(x, w, eps):
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * w.float()).to(x.dtype)


def reference(x0, x1, w0, w1, eps):
    return _rms(x0, w0, eps), _rms(x1, w1, eps)
