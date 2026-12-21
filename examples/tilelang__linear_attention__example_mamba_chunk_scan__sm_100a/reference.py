# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/linear_attention/example_mamba_chunk_scan.py (ref_program, ngroups 1, D of shape (nheads,);
# einsums written as matmuls)
"""out = (tril(cb * exp(dA_l - dA_s)) -> f16) @ (dt_s x_s) + (C_l . prev_states) exp(dA_l) + D_h x_l, rounded to f16."""
import torch


def reference(cb, x, dt, dA_cumsum, C, prev_states, D):
    b, s, h, p = x.shape
    nc, L = dt.shape[2], dt.shape[3]
    n = C.shape[-1]
    dA = dA_cumsum.float()                                                    # [b, h, c, l]
    seg = dA.unsqueeze(-1) - dA.unsqueeze(-2)                                 # [b, h, c, l, s]
    sd = cb.float().reshape(b, nc, 1, L, L) * torch.exp(seg).permute(0, 2, 1, 3, 4)   # [b, c, h, l, s]
    li = torch.arange(L, device=x.device).reshape(L, 1)
    si = torch.arange(L, device=x.device).reshape(1, L)
    sd = torch.where(li >= si, sd, 0.0).to(torch.float16).float()
    xs = x.float().reshape(b, nc, L, h, p).permute(0, 1, 3, 2, 4)            # [b, c, h, s, p]
    xs = xs * dt.float().permute(0, 2, 1, 3).reshape(b, nc, h, L, 1)
    out = sd @ xs                                                             # [b, c, h, l, p]
    cc = C.float().reshape(b, nc, 1, L, n)
    prev = cc @ prev_states.float().transpose(-1, -2)                         # [b, c, h, l, p]
    out = out + prev * torch.exp(dA.permute(0, 2, 1, 3)).reshape(b, nc, h, L, 1)
    out = out.permute(0, 1, 3, 2, 4).reshape(b, s, h, p)
    out = out + x.float() * D.float().reshape(1, 1, h, 1)
    return out.to(torch.float16)
