# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/indexerTopK.cu (tests: tests/unittest/_torch/thop/parallel/test_indexer_topk.py)
"""TRT-LLM indexer top-k decode: per row, the indices of the top_k largest logits among the first seq_len columns.

The kernel emits a set (order defined by shared atomic counters); this reference fixes descending order.
"""
import torch


def reference(logits, seq_lens, top_k):
    return torch.topk(logits, top_k, dim=-1).indices.to(torch.int32)
