# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_bwd_postprocess.py#L46-L135
"""Learnable-sink gradient: dsink[h] = sum_r -p_sink(r, h) * dpsum[r, h], p_sink = exp(sink[h] - lse[r, h])
(written exp2((sink - lse) * log2 e) as upstream), 1 where lse == -inf; fp32 sum, bf16 result.
"""
import math
import torch

LOG2_E = math.log2(math.e)


def reference(dpsum, lse, sink):
    s = sink.float().unsqueeze(0)
    p = torch.where(lse == -math.inf, torch.ones_like(lse), torch.exp2((s - lse) * LOG2_E))
    return (-(p * dpsum)).sum(dim=0).to(torch.bfloat16)
