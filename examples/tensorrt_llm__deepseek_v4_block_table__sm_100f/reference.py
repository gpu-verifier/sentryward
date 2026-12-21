# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu
"""TRT-LLM DeepSeek-V4 computeSlidingBlockTables: per (layer, attention type, request) row of block ids.

valid = valid_pool[l, a] and 0 <= pool_ids[l, a] < num_pools; row = block_offsets[pool_ids[l, a], copy_idx[t], 0, :]
(copy_idx in range); out = -1 if not valid, else (-1 if base == -1 else base * scales[l, a] + layer_offsets[l, a]).
"""
import torch


def reference(block_offsets, copy_idx, pool_ids, valid_pool, scales, layer_offsets):
    NP, CAP, _, MB = block_offsets.shape
    NL, NA = pool_ids.shape
    NT = copy_idx.shape[0]
    pid = pool_ids.reshape(-1)
    valid = valid_pool.reshape(-1) & (pid >= 0) & (pid < NP)                       # [NL*NA]
    rows = (pid.clamp(0, NP - 1).reshape(-1, 1) * CAP + copy_idx.long().reshape(1, -1)) * 2   # [NL*NA, NT]
    bo = block_offsets.reshape(NP * CAP * 2, MB).index_select(0, rows.reshape(-1)).reshape(NL * NA, NT, MB)
    sc = scales.reshape(-1, 1, 1)
    lo = layer_offsets.reshape(-1, 1, 1)
    val = torch.where(bo == -1, -1, bo * sc + lo)
    out = torch.where(valid.reshape(-1, 1, 1), val, -1)
    return out.reshape(NL, NA, NT, MB).to(torch.int32)
