# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/vllm/model_executor/layers/vocab_parallel_embedding.py
#         (get_masked_input_and_mask + F.embedding + masked_fill_, the eager path the fused kernel replaces)
"""Vocab-parallel embedding for one TP rank without added vocabulary: ids in [start, end) gather weight[id - start],
other ids give a zero row."""
import torch


def reference(input_ids, weight, org_vocab_start_index, org_vocab_end_index):
    ids = input_ids.to(torch.int64)
    mask = (ids >= org_vocab_start_index) & (ids < org_vocab_end_index)
    local = torch.where(mask, ids - org_vocab_start_index, torch.zeros_like(ids))
    rows = weight[local]
    return torch.where(mask.unsqueeze(-1), rows, torch.zeros_like(rows))
