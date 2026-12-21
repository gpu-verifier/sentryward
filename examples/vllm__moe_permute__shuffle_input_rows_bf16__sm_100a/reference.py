# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/moe/moe_permute_unpermute_op.cu#L251-L312
"""vLLM shuffle_rows: output[r, :] = input[dst2src_map[r], :] (gather of rows; in-range indices)."""
import torch


def reference(a, a_map):
    return a.index_select(0, a_map)
