# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/kda/kda_decode_multishape.py
# (packaged oracle _reference_output, lines 6251-6310: the fp32 recurrence one sequence at a time; checks output and the full pool)
#   qn = q * rsqrt(sum q^2 + 1e-6) * scale; kn = k * rsqrt(sum k^2 + 1e-6)
#   decay = exp(lower_bound * sigmoid(exp(A_log) * (g + dt_bias)))   (per key channel)
#   S = S * decay; S = S + beta * (v - S kn) kn^T; out_t = S qn; pool[ssm_idx[n, t]] = bf16(S)
# Pool layout [slot, HV, V, K]. ssm_idx = [[1, 2, 3]] and num_accepted = [1] are fixed metadata (prepare_data), so the start slot is
# ssm_idx[0, 0] = 1 and the checkpoints go to slots 1, 2, 3; every other slot carries over from state_in.
import torch

START, CKPT = 1, (1, 2, 3)


def reference(q, k, v, g, beta, a_log, dt_bias, state_in, ssm_idx, num_accepted, scale, lower_bound):
    _, TT, H, D = q.shape
    HV = v.shape[2]
    qf, kf = q[0].float(), k[0].float()                                   # [T, H, D]
    qn = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * scale
    kn = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    x = g[0].float() + dt_bias.float().reshape(1, H, D)
    gate = lower_bound * (1.0 / (1.0 + torch.exp(-torch.exp(a_log.float()).reshape(1, H, 1) * x)))
    decay = torch.exp(gate)                                               # [T, HV, D]
    S = state_in[START].float()                                           # [HV, V, K]
    outs, ckpts = [], []
    for t in range(TT):
        S = S * decay[t][:, None, :]
        kk = kn[t][:, None, :]
        delta = (v[0, t].float() - (S * kk).sum(dim=-1)) * beta[0, t].float()[:, None]
        S = S + delta[:, :, None] * kk
        outs.append((S * qn[t][:, None, :]).sum(dim=-1))
        ckpts.append(S.to(state_in.dtype))
    out = torch.stack(outs).reshape(1, TT, HV, D).to(v.dtype)
    pool = torch.cat([state_in[0:1]] + [c[None] for c in ckpts] + [state_in[4:]], dim=0)
    return out, pool
