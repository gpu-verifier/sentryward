# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/moe/cuteDsl/moeUtils.cu#L59-L113
# Test semantics: tests/unittest/_torch/moe/kernels/parallel/test_cute_dsl_moe.py L665-L678
"""CuTe-DSL MoE permute (bf16): permuted_x[i] = x[permuted_idx_to_expanded_idx[i] // top_k] for the valid rows
i < num_non_exiting_tiles * tile_size (every tile is full here: tile_idx_to_mn_limit[t] = (t + 1) * tile)."""
import torch


def reference(x, permuted_idx_to_expanded_idx, top_k, rows):
    e = permuted_idx_to_expanded_idx[:rows].long()
    return x.index_select(0, torch.floor_divide(e, top_k))
