# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/06-fused-attention.py
"""Triton tutorial 06 _attn_bwd, causal, with the launcher's input contract: K is arg_k = k * (sm_scale / ln 2), M the forward's
log2-sum-exp2 rows, D = rowsum(o * do) (_attn_bwd_preprocess).
P = exp2(Q K^T - M) on keys j <= i; dV = fp16(P)^T dO; dS = fp16(P * (dO V^T - D)); dK = sm_scale * dS^T Q; dQ = ln2 * dS K
(ln2 = 0.6931471824645996 as the kernel; K is pre-scaled), all stored as fp16. P and dS are rounded to the fp16 MMA inputs.
"""
import torch


def reference(Q, K, V, DO, M, D, sm_scale):
    q, k, v, do = Q.float(), K.float(), V.float(), DO.float()
    n = Q.shape[-2]
    row = torch.arange(n, device=Q.device).unsqueeze(-1)
    col = torch.arange(n, device=Q.device).unsqueeze(0)
    p = torch.where(col <= row, torch.exp2(q @ k.transpose(-1, -2) - M.unsqueeze(-1)), 0.0)
    dv = p.to(torch.float16).float().transpose(-1, -2) @ do
    dp = do @ v.transpose(-1, -2)
    ds = (p * (dp - D.unsqueeze(-1))).to(torch.float16).float()
    dk = (ds.transpose(-1, -2) @ q) * sm_scale
    dq = (ds @ k) * 0.6931471824645996
    return dq.to(torch.float16), dk.to(torch.float16), dv.to(torch.float16)
