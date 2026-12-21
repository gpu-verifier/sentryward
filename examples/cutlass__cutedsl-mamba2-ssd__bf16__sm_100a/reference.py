# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/attention/mamba2_ssd/mamba2_ssd_reference.py
# ssd_reference_lowprecision_intermediates (default --ref_lower_precision) -> ssd_minimal_discrete (Tri Dao's chunked SSD):
# A_cumsum is the kernel input cumsum_delta (run(): cumsum over L of delta * a), X = x * delta; intra-chunk
# Y_diag = sum_s (C_l.B_s) exp(cs_l - cs_s) X_s (s <= l); chunk states sum_l B_l exp(cs_end - cs_l) X_l; inter-chunk recurrence
# S_{c+1} = exp(cs_end_c) S_c + states_c (S_0 = 0); Y_off = (C_l . S_c) exp(cs_l); Y += D * x; final state = S_C.
# Layouts: x/y [B, EH, D, C, L], delta/cumsum_delta [B, EH, C, L], B/C [B, G, N, C, L], d [EH, D], fstate [B, EH, D, N].
# Head h uses group h // (EH / G).
import torch


def reference(x, delta, cumsum_delta, Bm, Cm, d):
    b, H, P, nc, L = x.shape
    G = Bm.shape[1]
    hg = torch.arange(H, device=x.device) // (H // G)
    xh = x.float().permute(0, 1, 3, 4, 2)                               # [b, H, nc, L, P]
    Bc = Bm.float()[:, hg].permute(0, 1, 3, 4, 2)                       # [b, H, nc, L, N]
    Cc = Cm.float()[:, hg].permute(0, 1, 3, 4, 2)
    cs = cumsum_delta.float()                                           # [b, H, nc, L]
    dtf = delta.float()
    pos = torch.arange(L, device=x.device)
    causal = pos[:, None] >= pos[None, :]
    CB = torch.matmul(Cc, Bc.transpose(-1, -2))                         # [b, H, nc, l, s]
    seg = cs[..., :, None] - cs[..., None, :]
    decay = torch.where(causal, torch.exp(torch.where(causal, seg, torch.zeros_like(seg))), torch.zeros_like(seg))
    y = torch.matmul(CB * decay * dtf[..., None, :], xh)                # [b, H, nc, l, P]
    dec_end = torch.exp(cs[..., -1:] - cs) * dtf                        # [b, H, nc, L]
    st = torch.matmul((xh * dec_end[..., None]).transpose(-1, -2), Bc)  # [b, H, nc, P, N]
    chunk_decay = torch.exp(cs[..., -1])                                # [b, H, nc]
    prev = torch.zeros_like(st[:, :, 0])
    prevs = []
    for c in range(nc):
        prevs.append(prev)
        prev = chunk_decay[:, :, c, None, None] * prev + st[:, :, c]
    S_prev = torch.stack(prevs, dim=2)                                  # [b, H, nc, P, N]
    y = y + torch.matmul(Cc, S_prev.transpose(-1, -2)) * torch.exp(cs)[..., None]
    y = y + d.float()[None, :, None, None, :] * xh
    return y.permute(0, 1, 4, 2, 3).to(torch.bfloat16), prev.to(torch.bfloat16)   # y [b,H,P,nc,L], fstate [b,H,P,N]
