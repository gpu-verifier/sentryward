# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/tinygemm2/tinygemm2_cuda.cu#L90-L110
# Kernel: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/tinygemm2/tinygemm2_kernel.cuh#L175-L470
"""tinygemm2 (torch.ops.trtllm.tinygemm2, F.linear semantics): out = bf16(input @ weight^T + bias), fp32 accumulation."""
import torch


def reference(act, weight, bias):
    return (act.float() @ weight.float().t() + bias.float()).to(torch.bfloat16)
