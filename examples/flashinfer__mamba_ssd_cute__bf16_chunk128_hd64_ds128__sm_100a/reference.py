# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/mamba/ssd_combined.py
# (SSDCombined cute backend: chunk_cumsum_fwd gives dA_cumsum (B,EH,C,L) and dt_processed; the SSD kernel computes the Mamba2
# chunked scan) and tests/mamba/triton_reference (chunk_state / state_passing / chunk_scan). No init states, no z, ngroups 1.
import torch


def reference(x, dt, dA_cumsum, Bm, Cm, D):
    b, T, H, P = x.shape
    nc, L = dt.shape[2], dt.shape[3]
    N = Bm.shape[3]
    xh = x.float().reshape(b, nc, L, H, P).permute(0, 3, 1, 2, 4)      # [b, H, nc, L, P]
    Bc = Bm.float().reshape(b, nc, L, N)[:, None]                      # [b, 1, nc, L, N] (ngroups = 1)
    Cc = Cm.float().reshape(b, nc, L, N)[:, None]
    cs = dA_cumsum.float()                                             # [b, H, nc, L]
    dtf = dt.float()
    pos = torch.arange(L, device=x.device)
    causal = pos[:, None] >= pos[None, :]                              # [l, s]
    CB = torch.matmul(Cc, Bc.transpose(-1, -2))                        # [b, 1, nc, l, s]
    seg = cs[..., :, None] - cs[..., None, :]                          # [b, H, nc, l, s]
    decay = torch.where(causal, torch.exp(torch.where(causal, seg, torch.zeros_like(seg))), torch.zeros_like(seg))
    y = torch.matmul(CB * decay * dtf[..., None, :], xh)               # [b, H, nc, l, P]
    dec_end = torch.exp(cs[..., -1:] - cs) * dtf                       # [b, H, nc, L]
    st = torch.matmul((xh * dec_end[..., None]).transpose(-1, -2), Bc)  # [b, H, nc, P, N]
    chunk_decay = torch.exp(cs[..., -1])                               # [b, H, nc]
    prev = torch.zeros_like(st[:, :, 0])
    prevs = []
    for c in range(nc):
        prevs.append(prev)
        prev = chunk_decay[:, :, c, None, None] * prev + st[:, :, c]
    S_prev = torch.stack(prevs, dim=2)                                 # [b, H, nc, P, N]
    y = y + torch.matmul(Cc, S_prev.transpose(-1, -2)) * torch.exp(cs)[..., None]
    y = y + D.float()[None, :, None, None, None] * xh
    return y.permute(0, 1, 4, 2, 3).to(torch.bfloat16), prev.to(torch.bfloat16)   # out [b,H,P,nc,L], fstate [b,H,P,N]
