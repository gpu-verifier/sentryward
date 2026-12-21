# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h
# Memory-efficient attention backward (no mask, no dropout; the algorithm comment in kernel_backward.h): per batch b, head h,
# P = exp(scale * Q K^T - lse), dV = P^T dO, dP = dO V^T, delta = rowsum(dO * O), dS = P * (dP - delta),
# dQ = scale * dS K, dK = scale * dS^T Q (fp32 accumulation; fp16 gradients; delta fp32 [B, H, M]). BMHK layout.
import torch


def reference(query, key, value, out, grad_out, logsumexp, scale):
    q, k, v, o, do = (t.float().permute(0, 2, 1, 3) for t in (query, key, value, out, grad_out))
    p = torch.exp(torch.matmul(q, k.transpose(-1, -2)) * scale - logsumexp.unsqueeze(-1))
    dv = torch.matmul(p.transpose(-1, -2), do)
    dp = torch.matmul(do, v.transpose(-1, -2))
    delta = torch.sum(do * o, dim=-1)
    ds = p * (dp - delta.unsqueeze(-1))
    dq = torch.matmul(ds, k) * scale
    dk = torch.matmul(ds.transpose(-1, -2), q) * scale
    return (dq.permute(0, 2, 1, 3).half(), dk.permute(0, 2, 1, 3).half(), dv.permute(0, 2, 1, 3).half(), delta)
