# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/tests/kernels/test_fp32_router_gemm.py
# (reference: torch.nn.functional.linear(x.float(), weight) in fp32)
"""vLLM fp32_router_gemm: router logits out = float(hidden_states) @ weight.T, fp32 accumulation and output."""
import torch


def reference(mat_a, mat_b):
    return torch.matmul(mat_a.float(), mat_b.t())
