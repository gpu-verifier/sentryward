# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/kda/recurrent_kda_decode_one_warp.py
# (oracle: flashinfer.kda_kernels.recurrent_kda.run_recurrent_kda @ f2e04400, decode, use_qk_l2norm_in_kernel, use_gate_in_kernel,
# Kimi K3 lower-bound gate). One KDA step per (sequence, head) with a per-key-channel decay:
#   qn = q * rsqrt(sum q^2 + 1e-6) * scale; kn = k * rsqrt(sum k^2 + 1e-6)
#   gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)); S = S * diag(exp(gate)) (on the K axis)
#   S = S + beta * (v - S kn) kn^T (beta is already a sigmoid output upstream); out = S qn
# State pool [slot, HV, V, K] bf16; the new S is stored (bf16) to slot ssm_state_indices[n]. cu_seqlens = arange(N + 1)
# (fixed metadata, one token per sequence).
import torch


def reference(q, k, v, g, beta, a_log, dt_bias, state, ssm_idx, cu, scale, lower_bound):
    _, Q, H, K = q.shape                       # one token per sequence (decode): token n belongs to sequence n
    HV, V = v.shape[2], v.shape[3]
    qf, kf = q[0].float(), k[0].float()        # [N, H, K]
    rq = torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * scale
    rk = torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qn, kn = qf * rq, kf * rk
    x = g[0].float() + dt_bias.float().reshape(1, H, K)
    gate = lower_bound * (1.0 / (1.0 + torch.exp(-torch.exp(a_log.float()).reshape(1, H, 1) * x)))
    eg = torch.exp(gate)                                                     # [N, HV, K] per-channel decay
    S = torch.index_select(state, 0, ssm_idx).float() * eg[:, :, None, :]    # [N, HV, V, K]
    kk = kn[:, :, None, :]
    delta = (v[0].float() - (S * kk).sum(dim=-1)) * beta[0].float()[..., None]
    S = S + delta[..., None] * kk
    out = (S * qn[:, :, None, :]).sum(dim=-1)                                # [N, HV, V]
    slots = state.shape[0]
    stored = S.to(state.dtype)
    slot_ids = torch.arange(slots, device=state.device)
    result = state.clone()
    for n in range(Q):
        result = torch.where((slot_ids == ssm_idx[n]).reshape(slots, 1, 1, 1), stored[n], result)
    return out.reshape(1, Q, HV, V).to(v.dtype), result

