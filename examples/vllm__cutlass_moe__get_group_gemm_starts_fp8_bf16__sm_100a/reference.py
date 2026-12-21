# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/quantization/w8a8/cutlass/moe/get_group_starts.cuh#L11-L31
"""vLLM CUTLASS MoE get_group_gemm_starts (e4m3 A/B, bf16 out, fp32 scales, per-token and per-channel scales): per expert e
the kernel writes the start addresses of its grouped-GEMM operands. In bytes:
  a_ptrs[e] = a + off[e]*k, b_ptrs[e] = b + e*k*n, out_ptrs[e] = out + 2*off[e]*n,
  a_scales_ptrs[e] = a_scales + 4*off[e], b_scales_ptrs[e] = b_scales + 4*n*e.
The base addresses are pointer parameters; they are passed here as reference parameters."""
import torch


def reference(expert_offsets, a_base, b_base, out_base, a_scales_base, b_scales_base, n, k):
    e = torch.arange(expert_offsets.shape[0], device=expert_offsets.device, dtype=torch.int64)
    off = expert_offsets
    return (a_base + off * k, b_base + e * k * n, out_base + 2 * off * n,
            a_scales_base + 4 * off, b_scales_base + 4 * n * e)
