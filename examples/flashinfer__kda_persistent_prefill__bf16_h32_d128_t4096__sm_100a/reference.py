# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/kda_kernels/persistent/kernel.py
"""FlashInfer recurrent_kda (backend cute-dsl-persistent), one sequence, Kimi Delta Attention forward.

Per head h and token t (kernel: gate = lb2/2 * tanh(exp(A_log)/2 * (g + dt_bias)) + lb2/2 in log2 space, beta = 0.5 + 0.5 tanh(b/2)):
  qn = q * rsqrt(sum q^2 + 1e-6) * scale, kn = k * rsqrt(sum k^2 + 1e-6)
  decay = exp(lower_bound * sigmoid(exp(A_log[h]) * (g + dt_bias[h])))       (per key dimension)
  S = S * decay (key axis); u = (v - S kn) * sigmoid(beta); S = S + u kn^T; out_t = S qn
S is the [V, K] state (kda.py: state [N, HV, V, K]), initial S = state0, final state f32.
Same contract as the corpus FlashKDA persistent reference (q/k L2 norm, lower-bound gate, sigmoid beta).
"""
import torch


def reference(q, k, v, g, beta, A_log, dt_bias, state0, scale, lower_bound):
    T = q.shape[0]
    qf, kf = q.float(), k.float()
    qn = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * scale
    kn = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    arg = torch.exp(A_log.float()).unsqueeze(-1) * (g.float() + dt_bias.float())    # [T, H, K]
    decay = torch.exp(lower_bound / (1.0 + torch.exp(-arg)))
    b = 1.0 / (1.0 + torch.exp(-beta.float()))                                       # [T, H]
    vf = v.float()
    S = state0.float()                                                               # [H, V, K]
    outs = []
    for t in range(T):
        S = S * decay[t].unsqueeze(1)
        pred = (S * kn[t].unsqueeze(1)).sum(dim=-1)                                   # [H, V]
        u = (vf[t] - pred) * b[t].unsqueeze(-1)
        S = S + u.unsqueeze(-1) * kn[t].unsqueeze(1)
        outs.append((S * qn[t].unsqueeze(1)).sum(dim=-1))
    return torch.stack(outs, dim=0).to(torch.bfloat16), S
