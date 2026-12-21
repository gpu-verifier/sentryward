# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/csrc/flash_attn/src/flash_fwd_kernel.h
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/tests/test_flash_attn.py (attention_ref)
"""Causal softmax attention (seqlen_q == seqlen_k): O = bf16(softmax(scale QK^T, causal) V), LSE = ln sum_k exp(scale q.k).
Inputs as (b, h, s, d). Scores are written as exp2(s * scale_log2); the row maximum cancels under ideal-real semantics
(as in the corpus FlashAttention references).
"""
import torch


def reference(Q, K, V, scale_log2):
    rows, cols = Q.shape[2], K.shape[2]
    score = (Q.float() @ K.float().transpose(-1, -2)) * scale_log2
    query = torch.arange(rows, device=Q.device).reshape(rows, 1)
    key = torch.arange(cols, device=Q.device).reshape(1, cols)
    score = torch.where(key <= query + cols - rows, score, -float("inf"))
    weight = torch.exp2(score)
    total = weight.sum(dim=-1, keepdim=True)
    out = (weight @ V.float()) / total
    return out.to(torch.bfloat16), torch.log(total).squeeze(-1)
