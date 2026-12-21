# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/quantization/w8a8/cutlass/moe/moe_data.cu#L55-L66
"""vLLM CUTLASS MoE compute_expert_offsets (swap_ab false): exclusive prefix sum of the per-expert row counts m = problem_sizes1[:, 0];
expert_offsets[j] = atomic_buffer[j] = sum_{i<j} m_i for j = 0..num_experts (int32 wrap-around arithmetic as the kernel)."""
import torch


def reference(problem_sizes1):
    m = problem_sizes1[:, 0]
    x = m.shape[0]
    j = torch.arange(x + 1, device=m.device)
    i = torch.arange(x, device=m.device)
    pre = torch.where(i[None, :] < j[:, None], m[None, :], 0).sum(dim=-1).to(torch.int32)
    return pre, pre
