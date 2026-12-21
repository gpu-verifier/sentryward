# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/gdn/fused_gdn_decode_16bit_kernel.cu
# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/gdn/fused_gdn_decode_kernel.cu
# Same semantics as the fp32-state kernel (fused_gdn_decode_kernel.cu).
"""vLLM fused GDN decode, 16-bit state kernel <bf16, ValueHeadsPerKeyHead 1, sigmoid gate>; one token per request.

Per request r (source = destination slot s = state_indices[r, 0], > 0) and value head h (key head = h):
  q = q_raw * rsqrt(sum q_raw^2 + 1e-6) * scale;  k = k_raw * rsqrt(sum k_raw^2 + 1e-6)
  g = -exp(A_log) * softplus(a + dt_bias);  beta = sigmoid(b)
  S = state[s] * exp(g);  delta = (v - S k) * beta;  S = S + delta k^T;  o = bf16(S q)
  out = bf16(o * rsqrt(mean(o^2) + eps) * norm_weight * sigmoid(gate));  state[s] = bf16(S)
"""
import torch

DIM = 128


def _sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))


def _softplus(x):
    return torch.where(x > 20.0, x, torch.log(1.0 + torch.exp(x)))


def reference(mixed_qkv, a, b, A_log, dt_bias, state_indices, state, output_gate, norm_weight, scale, norm_eps):
    requests = state_indices.shape[0]
    slots, hv = state.shape[0], state.shape[1]
    x = mixed_qkv.float().reshape(requests, 3, hv, DIM)      # [q heads | k heads | v heads], H == HV
    q_raw, k_raw, v = x[:, 0], x[:, 1], x[:, 2]
    q = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1.0e-6) * scale
    k = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1.0e-6)
    g = -torch.exp(A_log.float().reshape(1, hv)) * _softplus(a.float() + dt_bias.float().reshape(1, hv))
    decay = torch.exp(g)
    beta = _sigmoid(b.float())
    source = state_indices.reshape(requests)
    h = torch.index_select(state, 0, source).float() * decay.reshape(requests, hv, 1, 1)   # [R, HV, V, K]
    hk = (h * k.reshape(requests, hv, 1, DIM)).sum(dim=-1)
    delta = (v - hk) * beta.reshape(requests, hv, 1)
    h = h + delta.reshape(requests, hv, DIM, 1) * k.reshape(requests, hv, 1, DIM)
    o = (h * q.reshape(requests, hv, 1, DIM)).sum(dim=-1).to(torch.bfloat16).float()
    rstd = torch.rsqrt((o * o).sum(dim=-1, keepdim=True) / DIM + norm_eps)
    out = (o * rstd * norm_weight.float().reshape(1, 1, DIM) * _sigmoid(output_gate.float())).to(torch.bfloat16)
    updated = h.to(torch.bfloat16)
    slot_ids = torch.arange(1, slots, dtype=torch.int32, device=state.device)
    rest = state[1:]
    for r in range(requests):
        write = slot_ids == source[r:r + 1]
        rest = torch.where(write.reshape(slots - 1, 1, 1, 1), updated[r:r + 1], rest)
    table = torch.cat((state[0:1], rest), dim=0)
    return out, table
