# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/moe/cutlass/moe_lora_problem_builder.cu#L39-L115
"""TRT-LLM MoE LoRA problem builder: per permuted token i, the in-GEMM (1 x rank x in_hidden) and out-GEMM
(1 x (rank>0 ? out_hidden : 0) x rank) problem sizes, operand addresses and leading dimensions; split-K offsets
i * max_lora_rank * splitk_slices for i in [0, P] (the last entry is the sentinel)."""
import torch


def reference(permuted_ranks, permuted_ptrs, input_base, lowrank_workspace, output_base, in_hidden_size,
              out_hidden_size, max_lora_rank, dtype_bytes, splitk_slices, output_dtype_bytes):
    r = permuted_ranks.long()
    P = r.shape[0]
    dev = r.device
    i = torch.arange(P, dtype=torch.int64, device=dev)
    one = torch.ones_like(r)
    full = lambda v: one * v
    out_n = torch.where(r > 0, full(out_hidden_size), torch.zeros_like(r))
    ps_in = torch.stack([one, r, full(in_hidden_size)], 1).to(torch.int32)
    ps_out = torch.stack([one, out_n, r], 1).to(torch.int32)
    a_in = input_base + i * (in_hidden_size * dtype_bytes)
    d_in = lowrank_workspace + i * (max_lora_rank * dtype_bytes)
    d_out = output_base + i * (out_hidden_size * output_dtype_bytes)
    ptrs = permuted_ptrs.long()
    split = torch.arange(P + 1, dtype=torch.int64, device=dev) * (max_lora_rank * splitk_slices)
    return (ps_in, ps_out, a_in, ptrs[:, 0].clone(), d_in, ptrs[:, 1].clone(), d_out,
            full(in_hidden_size), full(in_hidden_size), full(max_lora_rank), r, full(out_hidden_size), split)
