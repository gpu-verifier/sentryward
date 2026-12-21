# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/thop/dsv3RouterGemmOp.cpp#L147-L210
# Kernel: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/dsv3MinLatencyKernels/dsv3RouterGemm.cu#L51-L196
"""dsv3_router_gemm_op: f32 logits = hidden(bf16) @ W^T (fp32 accumulation)."""
import torch


def reference(hidden, weight):
    return hidden.float() @ weight.float().t()
