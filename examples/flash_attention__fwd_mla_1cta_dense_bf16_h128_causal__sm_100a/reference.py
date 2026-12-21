# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_fwd_mla_1cta_sm100.py
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/tests/cute/test_flash_attn_mla.py
"""Dense absorbed-MLA attention (MQA: one kv head), causal bottom-right aligned (key <= query + s_k - s_q):
score = Q K^T + Qv V^T (d_rope 64 + d_v 512); O = bf16(softmax(scale score) V); LSE = ln sum exp(scale score).
Q (b, h, s_q, 64), Qv (b, h, s_q, 512), K (b, 1, s_k, 64), V (b, 1, s_k, 512); scores as exp2(score * scale_log2).
"""
import torch


def reference(Q, Qv, K, V, scale_log2):
    rows, cols = Q.shape[2], K.shape[2]
    score = (Q.float() @ K.float().transpose(-1, -2) + Qv.float() @ V.float().transpose(-1, -2)) * scale_log2
    query = torch.arange(rows, device=Q.device).reshape(rows, 1)
    key = torch.arange(cols, device=Q.device).reshape(1, cols)
    score = torch.where(key <= query + cols - rows, score, -float("inf"))
    weight = torch.exp2(score)
    total = weight.sum(dim=-1, keepdim=True)
    out = (weight @ V.float()) / total
    return out.to(torch.bfloat16), torch.log(total).squeeze(-1)
