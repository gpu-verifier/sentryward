# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/scatterKvSlots.cu
"""TRT-LLM scatter_kv_slots_ (no dst2, no src): write token e's K and V rows into pool slot dst[e].

pool [pages, 2, heads, tokens_per_page, head_dim]; slot s -> (page s // tpp, row s % tpp).
"""
import torch


def reference(pool, k, v, dst):
    P, _, H, TPP, D = pool.shape
    rows = pool.permute(0, 3, 1, 2, 4).reshape(P * TPP, 2, H, D)          # [slot, kv, head, dim]
    slot_ids = torch.arange(P * TPP, device=pool.device).reshape(-1, 1, 1, 1)
    kv = torch.stack([k, v], dim=1)                                        # [entries, 2, heads, dim]
    for e in range(k.shape[0]):
        rows = torch.where(slot_ids == dst[e], kv[e].unsqueeze(0), rows)
    return rows.reshape(P, TPP, 2, H, D).permute(0, 2, 3, 1, 4).contiguous()
