# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/moe/trtllmGen/DevKernel.cu#L971-L1016
"""TRT-LLM trtllm-gen MoE finalize: final_out[t] = sum_k expert_weights[t, k] * gemm2_out[expandedIdxToPermutedIdx[t*K + k]]
(fp32 accumulation, bf16 output; every routed expert is local here)."""
import torch


def reference(gemm2_out, expert_weights, expanded_idx_to_permuted_idx):
    T, K = expert_weights.shape
    p = expanded_idx_to_permuted_idx.long().reshape(T, K)
    rows = gemm2_out.float()[p]                                   # [T, K, H]
    out = (expert_weights.float().unsqueeze(-1) * rows).sum(1)
    return out.to(torch.bfloat16)
