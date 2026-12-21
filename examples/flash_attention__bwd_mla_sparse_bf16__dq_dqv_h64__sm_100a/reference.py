# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_bwd_mla_dq_dqv_sm100_h64.py#L1-L33
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/topk_gather_kv.py
"""Sparse-MLA backward dQ/dQv GEMM, 64-head kernel: per token, dQ = dS @ K[I], dQv = dS @ V[I].

dS (b, s_q, 64, top_k) bf16, K (b, s_k, 64) bf16, V (b, s_k, 512) bf16, I (b, s_q, top_k) int32.
Gathered rows with I outside [0, seqlen_k) are zero-filled (predicated cp.async.cg with src-size 0).
Accumulation in float, outputs rounded to bf16; no scaling in the epilogue.
"""
import torch


def reference(dS, K, V, I, seqlen_k):
    batch, seqlen_q, _, topk = dS.shape
    rows = K.shape[1]
    valid = (I >= 0) & (I < seqlen_k)
    safe = torch.where(valid, I, 0).long()
    base = (torch.arange(batch, device=I.device) * rows).reshape(batch, 1, 1)
    flat = (base + safe).reshape(-1)

    def gather(cache):
        selected = cache.reshape(batch * rows, cache.shape[-1]).index_select(0, flat)
        selected = selected.reshape(batch, seqlen_q, topk, cache.shape[-1]).float()
        return torch.where(valid.unsqueeze(-1), selected, 0.0)

    ds = dS.float()
    return (ds @ gather(K)).to(torch.bfloat16), (ds @ gather(V)).to(torch.bfloat16)
