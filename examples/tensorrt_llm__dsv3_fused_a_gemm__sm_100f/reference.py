# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/thop/dsv3FusedAGemmOp.cpp#L31-L100
# Kernel: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/dsv3MinLatencyKernels/dsv3FusedAGemm.cu#L576-L695
"""dsv3_fused_a_gemm_op: out[t, o] = bf16(sum_i act[t, i] * W[o, i]) (fp32 accumulation; the op's mat_b is column-major [hd_in, hd_out])."""
import torch


def reference(act, weight):
    return (act.float() @ weight.float().t()).to(torch.bfloat16)
