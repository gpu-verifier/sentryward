# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tests/unittest/_torch/kernels/parallel_hw_agnostic/test_logits_bitmask_op.py
"""TRT-LLM logits_bitmask (contiguous, no d2t): token v of row b is masked to -inf when the row has guided decoding
(token_mask[b] != 0) and bit (v % 32) of bitmask[b, v // 32] is 0."""
import torch


def reference(logits, bitmask, token_mask):
    B, V = logits.shape
    bits = [torch.bitwise_and(bitmask, (1 << k) - (1 << 32 if k == 31 else 0)) == 0 for k in range(32)]
    disallowed = torch.stack(bits, dim=-1).reshape(B, -1)[:, :V]
    masked = disallowed & (token_mask != 0).unsqueeze(1)
    return torch.where(masked, float("-inf"), logits)
