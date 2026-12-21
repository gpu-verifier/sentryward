# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/mambaConv1dKernels.cu#L213-L519
# Mamba conv1d (context): depthwise causal conv of width dconv over tokens + bias, optional SiLU; state <- last dconv-1 inputs.
"""Mamba conv1d context step for one 256-token sequence without input state."""
import torch


def reference(Xa, W, Bias):
    t, d = Xa.shape
    x = Xa.float()
    ext = torch.cat([torch.zeros(3, d, dtype=torch.float32, device=Xa.device), x], dim=0)
    w = W.float()
    v = Bias.float() + ext[0:t] * w[0] + ext[1:t + 1] * w[1] + ext[2:t + 2] * w[2] + ext[3:t + 3] * w[3]
    y = v / (1.0 + torch.exp(-v))
    return y.to(torch.bfloat16), Xa[t - 3:t].reshape(1, 3, d)
