# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/vllm/_custom_ops.py#L359-L372
"""vLLM apply_repetition_penalties (torch reference apply_repetition_penalties_torch): for tokens seen in the prompt or the
output, positive logits are divided by the sequence's penalty and other logits are multiplied by it.

Upstream's torch reference multiplies by 1/penalty; in exact arithmetic this is logit / penalty (the CUDA kernel's form).
"""
import torch


def reference(logits, prompt_mask, output_mask, repetition_penalties):
    p = repetition_penalties.unsqueeze(1)
    scaled = torch.where(logits > 0, logits / p, logits * p)
    return torch.where(prompt_mask | output_mask, scaled, logits)
