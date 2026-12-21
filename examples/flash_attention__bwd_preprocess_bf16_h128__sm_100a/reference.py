# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_bwd_preprocess.py
"""Backward preprocess (no dLSE, no O residual, no varlen): dpsum = rowsum(O * dO) in fp32, lse_log2 = lse * log2(e)
(0 where lse == -inf), dq_accum = 0. O/dO (b, s, h, d) bf16; dpsum/lse/lse_log2 (b, h, s) fp32; dq_accum (b, h, s*d) fp32.
"""
import math
import torch

LOG2_E = math.log2(math.e)


def reference(out, dout, lse):
    dpsum = (out.float() * dout.float()).sum(dim=-1).permute(0, 2, 1)
    lse_log2 = torch.where(lse == -math.inf, torch.zeros_like(lse), lse * LOG2_E)
    b, s, h, d = out.shape
    dq_accum = torch.zeros((b, h, s * d), dtype=torch.float32, device=out.device)
    return dpsum, lse_log2, dq_accum
