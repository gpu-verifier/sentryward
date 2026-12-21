# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/linear_attention/example_retention_fwd.py (chunk_retention_fwd_kernel; FLA chunk_retention).
"""Retention: O[t] = sum_{j <= t} gamma_h^(t - j) (scale q_t . k_j) v_j, gamma_h = 1 - 2^(-5 - h), scale = DK^-0.5.
The kernel writes one partial output per 64-wide DK block (the caller sums them, postprocess()); the reference
returns the same per-block partials: O[ik] uses q[..., ik*64:(ik+1)*64] and k[..., ik*64:(ik+1)*64]."""
import math

import torch


def reference(Q, K, V):
    b, s, h, dk = Q.shape
    scale = dk ** -0.5
    q = Q.float().permute(0, 2, 1, 3) * scale                                  # [b, h, s, dk]
    k = K.float().permute(0, 2, 1, 3)
    v = V.float().permute(0, 2, 1, 3)
    log_decay = torch.log(1.0 - torch.exp2(-5.0 - torch.arange(h, device=Q.device, dtype=torch.float32))) * (1.0 / math.log(2.0))
    t = torch.arange(s, device=Q.device, dtype=torch.float32)
    diff = t.reshape(s, 1) - t.reshape(1, s)
    decay = torch.where(diff >= 0, torch.exp2(diff.reshape(1, s, s) * log_decay.reshape(h, 1, 1)), 0.0)  # [h, s, s]
    outs = []
    for ik in range(dk // 64):
        sc = q[..., ik * 64:(ik + 1) * 64] @ k[..., ik * 64:(ik + 1) * 64].transpose(-1, -2)   # [b, h, s, s]
        o = (sc * decay) @ v                                                    # [b, h, s, dv]
        outs.append(o.permute(0, 2, 1, 3))
    return torch.stack(outs, dim=0).to(torch.float16)
