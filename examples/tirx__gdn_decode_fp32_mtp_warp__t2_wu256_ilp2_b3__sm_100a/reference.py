# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_fp32_mtp_warp.py
# (oracle: flashinfer gdn_kernels/gdn_decode_mtp.py @ f2e04400; gated delta rule MTP decode with f32 state [slot, HV, V, K],
# softplus beta 1 threshold 20, use_qk_l2norm_in_kernel, scale 1/sqrt(K)).
"""T gated-delta-rule steps per (batch, v head); v head hv uses q/k head hv // (HV / H).

Per t: qn = q * rsqrt(sum q^2 + 1e-6) * K^-0.5; kn = k * rsqrt(sum k^2 + 1e-6);
g = exp(-exp(A_log) * softplus(a + dt_bias)) (softplus(x) = x for x > 20); beta = sigmoid(b);
S = g S; S = S + beta (v - S kn) kn^T; out_t = S qn (bf16). The final S (f32) is stored to slot read_indices[b].
"""
import torch


def reference(q, k, v, A_log, a, dt_bias, b_gate, state, read_indices):
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    R = HV // H
    slots = state.shape[0]
    S = torch.index_select(state, 0, read_indices).float().reshape(B, H, R, V, K)
    eA = torch.exp(A_log.float())[None, :]
    outs = []
    for t in range(T):
        qf, kf = q[:, t].float(), k[:, t].float()                              # [B, H, K]
        qn = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (K ** -0.5)
        kn = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
        x = a[:, t].float() + dt_bias.float()[None, :]                        # [B, HV]
        sp = torch.where(x <= 20.0, torch.log(1.0 + torch.exp(x)), x)
        g = torch.exp(-eA * sp).reshape(B, H, R, 1, 1)
        beta = (1.0 / (1.0 + torch.exp(-b_gate[:, t].float()))).reshape(B, H, R, 1)
        kk = kn.reshape(B, H, 1, 1, K)
        S = S * g
        delta = (v[:, t].float().reshape(B, H, R, V) - (S * kk).sum(dim=-1)) * beta
        S = S + delta[..., None] * kk
        out = (S * qn.reshape(B, H, 1, 1, K)).sum(dim=-1)                       # [B, H, R, V]
        outs.append(out.reshape(B, HV, V).to(v.dtype))
    output = torch.stack(outs, dim=1)                                           # [B, T, HV, V]
    stored = S.reshape(B, HV, V, K)
    slot_ids = torch.arange(slots, device=state.device)
    result = state.clone()
    for b in range(B):
        result = torch.where((slot_ids == read_indices[b]).reshape(slots, 1, 1, 1), stored[b], result)
    return output, result
