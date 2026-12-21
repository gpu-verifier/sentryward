# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/activation_kernels.cu (masked_act_and_mul_kernel)
#         tests/kernels/core/test_activation.py test_masked_moe_activation_dispatch (reference: SiluAndMul on the valid prefix)
"""vLLM masked silu_and_mul for batched experts [E, T, 2d].

For expert e with n = clamp(valid_token_counts[e], 0, max_num_tokens): rows t < n get bf16(silu(x) * y)
(x = input[e, t, :d], y = input[e, t, d:], in float); rows t >= n are not written and keep their contents.
"""
import torch


def reference(input, valid_token_counts, out, max_num_tokens):
    d = input.shape[-1] // 2
    x = input[..., :d].float()
    y = input[..., d:].float()
    value = (x / (1.0 + torch.exp(-x)) * y).to(input.dtype)
    rows = torch.arange(input.shape[1], device=input.device)
    n = torch.clamp(valid_token_counts.to(torch.int64), 0, max_num_tokens)
    valid = rows.reshape(1, -1) < n.reshape(-1, 1)
    return torch.where(valid.unsqueeze(-1), value, out)
