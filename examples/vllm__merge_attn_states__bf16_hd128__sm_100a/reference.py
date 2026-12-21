# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/tests/kernels/attention/test_merge_attn_states.py#L31-L80
# and csrc/attention/merge_attn_states.cu (merge_attn_states_kernel, section 2.2 of arXiv 2501.01005)
"""vLLM merge_attn_states (bf16 in/out, no output_lse, no fp8 scale): merge two partial attention results by their
log-sum-exp. +inf lse values count as -inf; when both are -inf the kernel emits the prefix output unchanged.
Arithmetic in float, one rounding to bf16 at the end (as the kernel and the torch reference)."""
import torch


def reference(prefix_output, prefix_lse, suffix_output, suffix_lse):
    p_lse = torch.where(prefix_lse == float("inf"), float("-inf"), prefix_lse)
    s_lse = torch.where(suffix_lse == float("inf"), float("-inf"), suffix_lse)
    max_lse = torch.maximum(p_lse, s_lse)
    p_se = torch.exp(p_lse - max_lse)
    s_se = torch.exp(s_lse - max_lse)
    out_se = p_se + s_se
    p_scale = (p_se / out_se).transpose(0, 1).unsqueeze(2)
    s_scale = (s_se / out_se).transpose(0, 1).unsqueeze(2)
    merged = prefix_output.float() * p_scale + suffix_output.float() * s_scale
    both_ninf = (max_lse == float("-inf")).transpose(0, 1).unsqueeze(2)
    return torch.where(both_ninf, prefix_output.float(), merged).to(torch.bfloat16)
