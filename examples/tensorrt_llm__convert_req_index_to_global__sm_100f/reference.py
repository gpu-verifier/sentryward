# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/convertReqIndexToGlobal.cu
"""TRT-LLM convertReqIndexToGlobal: map request-local top-k token ids to global KV-pool rows.

For tok = topk[t, c] (>= 0 here): blk = tok // block_size, off = tok % block_size + layer_id * block_size,
out = block_table[req[t], blk] * stride_factor + off. (The -1 cases do not occur under the declared contracts.)
"""
import torch


def reference(req_idx, block_table, topk_indices, block_size, stride_factor, layer_id):
    T, K = topk_indices.shape
    mb = block_table.shape[1]
    tok = topk_indices.long()
    blk = tok // block_size
    off = tok % block_size + layer_id * block_size
    flat = (req_idx.long().reshape(T, 1) * mb + blk).reshape(-1)
    base = block_table.reshape(-1).index_select(0, flat).reshape(T, K).long()
    return (base * stride_factor + off).to(torch.int32)
