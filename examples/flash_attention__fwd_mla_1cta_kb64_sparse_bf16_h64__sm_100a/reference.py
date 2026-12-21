# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_fwd_mla_1cta_kb64_sm100.py
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/tests/cute/test_flash_attn_mla.py#L1245-L1290
"""Sparse (top-k gather) absorbed-MLA forward, non-causal: for each (b, query s) the keys are I[b, s, :] (shared by the
64 heads, one kv head); gathered rows outside [0, s_k) are masked. score = q.K[i] + qv.V[i];
O = bf16(softmax(scale score) V[I]); LSE = ln sum exp(scale score). Q (b, h, s_q, 64), Qv (b, h, s_q, 512),
K (b, 1, s_k, 64), V (b, 1, s_k, 512), I (b, s_q, topk); scores as exp2(score * scale_log2).
"""
import torch


def reference(Q, Qv, K, V, I, scale_log2):
    b, h, sq, dr = Q.shape
    sk, dv = K.shape[2], V.shape[3]
    topk = I.shape[2]
    valid = (I >= 0) & (I < sk)
    safe = torch.where(valid, I, 0).long()
    base = (torch.arange(b, device=I.device) * sk).reshape(b, 1, 1)
    flat = (base + safe).reshape(-1)
    kg = K.reshape(b * sk, dr).index_select(0, flat).reshape(b, 1, sq, topk, dr).float()
    vg = V.reshape(b * sk, dv).index_select(0, flat).reshape(b, 1, sq, topk, dv).float()
    q = Q.float().unsqueeze(3)                                   # (b, h, sq, 1, dr)
    qv = Qv.float().unsqueeze(3)
    score = ((q * kg).sum(dim=-1) + (qv * vg).sum(dim=-1)) * scale_log2   # (b, h, sq, topk)
    score = torch.where(valid.unsqueeze(1), score, -float("inf"))
    weight = torch.exp2(score)
    total = weight.sum(dim=-1, keepdim=True)
    out = (weight.unsqueeze(-1) * vg).sum(dim=3) / total
    return out.to(torch.bfloat16), torch.log(total).squeeze(-1)
