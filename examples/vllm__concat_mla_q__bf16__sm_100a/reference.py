# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/concat_mla_q.cuh ; tests/kernels/test_concat_mla_q.py
"""vLLM concat_mla_q: q_out = cat(ql_nope, q_pe) along the last dim."""
import torch


def reference(ql_nope, q_pe):
    return torch.cat([ql_nope, q_pe], dim=-1)
