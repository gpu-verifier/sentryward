# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/moe/cutlass/moe_kernels.cu#L1393-L1560
"""TRT-LLM expandInputRows (no quantization): duplicate and permute token rows into expert-sorted order.
u = permuted_row_to_unpermuted_row[r] = k_rank * num_tokens + token; permuted_x[r] = x[token];
permuted_scales[r] = unpermuted_scales[token, k_rank] = unpermuted_scales.T.flatten()[u]."""
import torch


def reference(x, unpermuted_scales, permuted_row_to_unpermuted_row, num_tokens):
    u = permuted_row_to_unpermuted_row.long()
    tok = torch.remainder(u, num_tokens)
    return x.index_select(0, tok), unpermuted_scales.t().reshape(-1).index_select(0, u)
