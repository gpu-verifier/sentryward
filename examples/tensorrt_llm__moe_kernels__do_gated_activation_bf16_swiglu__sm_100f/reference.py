# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/moe/cutlass/moe_kernels.cu#L2213-L2309
# GLUAdaptor<SiLu>::operator()(gate, linear) = silu(gate) * linear (moe_kernels.cuh L46-L59); fc1 row = [linear | gate].
import torch


def reference(fc1_result):
    i = fc1_result.shape[-1] // 2
    linear = fc1_result[..., :i].float()
    gate = fc1_result[..., i:].float()
    return (gate / (1.0 + torch.exp(-gate)) * linear).to(torch.bfloat16)
