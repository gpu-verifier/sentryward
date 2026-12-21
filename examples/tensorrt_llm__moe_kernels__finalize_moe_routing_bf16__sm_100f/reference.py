# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/moe/cutlass/moe_kernels.cu#L1951-L2035
"""TRT-LLM finalizeMoeRouting (ScaleMode::DEFAULT, no bias): un-permute the fc2 rows and reduce over top-k with the
routing weights. All selected experts are local (ep_size 1), so every k contributes:
final_output[t] = sum_k token_final_scales[t, k] * fc2_result[unpermuted_row_to_permuted_row[k * T + t]] (fp32 sum, bf16 out)."""
import torch


def reference(fc2_result, token_final_scales, unpermuted_row_to_permuted_row, num_tokens):
    T = num_tokens
    K = token_final_scales.shape[1]
    idx = unpermuted_row_to_permuted_row.long().reshape(K, T)          # [k, t]
    rows = fc2_result.float()[idx]                                      # [K, T, H]
    out = (token_final_scales.float().t().unsqueeze(-1) * rows).sum(0)  # [T, H]
    return out.to(torch.bfloat16)
