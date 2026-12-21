# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_bf16_ilp4.py
# (oracle: flashinfer.gdn_kernels.gdn_decode_bf16_state.gated_delta_rule_mtp @ f2e04400; gated delta rule decode step with
# bf16 state [slot, HV, V, K], softplus beta 1 threshold 20, use_qk_l2norm_in_kernel, scale 1/sqrt(K)).
"""One gated-delta-rule decode step per (batch, v head); v head hv uses q/k head hv // (HV / H).

qn = q * rsqrt(sum q^2 + 1e-6) * K^-0.5; kn = k * rsqrt(sum k^2 + 1e-6)
g = exp(-exp(A_log) * softplus(a + dt_bias)) (softplus(x) = x for x > 20); beta = sigmoid(b)
S = g * state[read_indices[b], hv]; S = S + beta * (v - S kn) kn^T; out = S qn; the new S is stored (bf16) to the same slot.
"""
import torch


def reference(q, k, v, A_log, a, dt_bias, b_gate, state, read_indices):
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    R = HV // H
    slots = state.shape[0]
    qf, kf = q[:, 0].float(), k[:, 0].float()                                  # [B, H, K]
    qn = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (K ** -0.5)
    kn = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    x = a[:, 0].float() + dt_bias.float()[None, :]                            # [B, HV]
    sp = torch.where(x <= 20.0, torch.log(1.0 + torch.exp(x)), x)
    g = torch.exp(-torch.exp(A_log.float())[None, :] * sp).reshape(B, H, R, 1, 1)
    beta = (1.0 / (1.0 + torch.exp(-b_gate[:, 0].float()))).reshape(B, H, R, 1)
    S = torch.index_select(state, 0, read_indices).float().reshape(B, H, R, V, K) * g
    kk = kn.reshape(B, H, 1, 1, K)
    delta = (v[:, 0].float().reshape(B, H, R, V) - (S * kk).sum(dim=-1)) * beta
    S = S + delta[..., None] * kk
    out = (S * qn.reshape(B, H, 1, 1, K)).sum(dim=-1)                           # [B, H, R, V]
    output = out.reshape(B, 1, HV, V).to(v.dtype)
    stored = S.reshape(B, HV, V, K).to(state.dtype)
    slot_ids = torch.arange(slots, device=state.device)
    result = state.clone()
    for b in range(B):
        result = torch.where((slot_ids == read_indices[b]).reshape(slots, 1, 1, 1), stored[b], result)
    return output, result
