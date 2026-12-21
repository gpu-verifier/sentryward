# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/gdn_kernels/gdn_decode_bf16_state.py
"""FlashInfer gated delta rule decode (pretranspose layout, bf16 state, T = 1), gdn_wide_vec_kernel_t1.

For sequence n, value head hv (q/k head h = hv // (HV/H)), slot s = h0_indices[n]:
  qn = q * rsqrt(sum q^2 + 1e-6) * scale, kn = k * rsqrt(sum k^2 + 1e-6)          (use_qk_l2norm, scale = 1/sqrt(128))
  g = exp(-exp(A_log[hv]) * softplus(a + dt_bias[hv])), softplus(x) = log(1 + exp(x)) if x <= 20 else x
  beta = 1 / (1 + exp(-b))
  S = g * float(state[s, hv])                         (V x K)
  vn = (v - S kn) * beta;  S = S + vn kn^T;  o = bf16(S qn);  state[s, hv] = bf16(S)
Test reference: tests/gdn (recurrent gated delta rule in float).
"""
import torch

B, HV, H, K, V = 8, 64, 16, 128, 128
SCALE = 1.0 / (128 ** 0.5)


def _l2(x):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)


def reference(state, A_log, a, dt_bias, q, k, v, b_gate, h0_indices):
    dev = state.device
    hidx = torch.arange(HV, device=dev) // (HV // H)
    qn = (_l2(q[:, 0].float()) * SCALE)[:, hidx]             # [B, HV, K]
    kn = _l2(k[:, 0].float())[:, hidx]
    x = a[:, 0].float() + dt_bias.float()
    sp = torch.where(x <= 20.0, torch.log(1.0 + torch.exp(x)), x)
    g = torch.exp(-torch.exp(A_log.float()) * sp)            # [B, HV]
    beta = 1.0 / (1.0 + torch.exp(-b_gate[:, 0].float()))
    slots = h0_indices.long()
    S = torch.index_select(state, 0, slots).float() * g[:, :, None, None]   # [B, HV, V, K]
    s = (S * kn[:, :, None, :]).sum(dim=-1)                   # [B, HV, V]
    vn = (v[:, 0].float() - s) * beta[:, :, None]
    S = S + vn[:, :, :, None] * kn[:, :, None, :]
    o = (S * qn[:, :, None, :]).sum(dim=-1).to(torch.bfloat16).unsqueeze(1)   # [B, 1, HV, V]
    Sb = S.to(torch.bfloat16)
    rows = torch.arange(state.shape[0], device=dev)
    new_state = state
    for n in range(B):
        hit = (rows == slots[n]).reshape(-1, 1, 1, 1)
        new_state = torch.where(hit, Sb[n].unsqueeze(0), new_state)
    return o, new_state
