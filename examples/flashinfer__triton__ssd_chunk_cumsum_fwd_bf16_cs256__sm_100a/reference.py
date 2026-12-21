# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/triton/kernels/ssd_chunk_state.py
"""Mamba2 SSD chunk cumsum (FlashInfer _chunk_cumsum_fwd_kernel, adapted from mamba_ssm ssd_chunk_state.py):
dt_out[b, h, c, i] = clamp(softplus(dt[b, c*cs + i, h] + dt_bias[h]), dt_min, dt_max),
softplus(x) = log(exp(x) + 1) if x <= 20 else x (the Triton-3 softplus of the file);
dA_cumsum[b, h, c, i] = sum_{j <= i} dt_out[b, h, c, j] * A[h].
The inclusive scan is a masked sum over the chunk.
"""
import torch


def reference(dt, A, dt_bias, dt_min, dt_max):
    b, s, h = dt.shape
    cs = 256
    nc = s // cs
    x = dt.float().reshape(b, nc, cs, h).permute(0, 3, 1, 2)          # [b, h, c, i]
    x = x + dt_bias.reshape(1, h, 1, 1)
    x = torch.where(x <= 20.0, torch.log(torch.exp(x) + 1.0), x)
    x = torch.clamp(x, dt_min, dt_max)
    da = x * A.reshape(1, h, 1, 1)
    i = torch.arange(cs, device=dt.device).reshape(1, 1, 1, cs, 1)
    j = torch.arange(cs, device=dt.device).reshape(1, 1, 1, 1, cs)
    cum = torch.where(j <= i, da.unsqueeze(3), 0.0).sum(dim=4)       # [b, h, c, i]
    return x, cum
