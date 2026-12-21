# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/mamba/selective_scan_fwd.cu
# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/tests/kernels/mamba/test_mamba_ssm.py (selective_scan_ref)
"""vLLM Mamba-1 selective scan forward, varlen prefill with z gate, no initial state, one group, non-APC.

u, delta, z: [d, T] bf16 (T = total tokens, sequences given by query_start_loc); A: [d, n] fp32;
B, C: [1, n, T] bf16; D, delta_bias: [d] fp32.  Per sequence [s0, s1) and channel:
  dt = softplus(delta + delta_bias)   (kernel: x <= 20 ? log1p(exp(x)) : x)
  x_t = exp(dt_t * A) * x_{t-1} + dt_t * u_t * B_t,  x_{s0-1} = 0
  y_t = sum_n x_t * C_t + D * u_t
Outputs: out (written over delta) = bf16(y); out_z (written over z) = bf16(y * silu(z));
ssm_states[cache_indices[seq]] = bf16(final x) (other slots unchanged).
"""
import torch


def reference(u, delta, z, A, B, C, D, delta_bias, ssm_states, cache_indices, first_seq_len):
    dim, total = u.shape
    dstate = A.shape[1]
    slots = ssm_states.shape[0]
    x_in = u.float()
    dt = delta.float() + delta_bias.float().reshape(dim, 1)
    dt = torch.where(dt <= 20.0, torch.log(1.0 + torch.exp(dt)), dt)
    a = A.float()
    b = B.float().reshape(dstate, total)
    c = C.float().reshape(dstate, total)
    outs, finals = [], []
    seq_starts = [0, first_seq_len]  # two sequences
    bounds = seq_starts + [total]
    for s in range(len(seq_starts)):
        state = torch.zeros(dim, dstate, dtype=torch.float32, device=u.device)
        for t in range(bounds[s], bounds[s + 1]):
            dt_t = dt[:, t].reshape(dim, 1)
            state = torch.exp(dt_t * a) * state + (dt_t * x_in[:, t].reshape(dim, 1)) * b[:, t].reshape(1, dstate)
            outs.append((state * c[:, t].reshape(1, dstate)).sum(dim=-1) + D.float() * x_in[:, t])
        finals.append(state.to(torch.bfloat16))
    y = torch.stack(outs, dim=-1)
    zf = z.float()
    out_z = (y * (zf / (1.0 + torch.exp(-zf)))).to(torch.bfloat16)
    slot_ids = torch.arange(0, slots, dtype=torch.int32, device=u.device)
    table = ssm_states
    for s in range(len(seq_starts)):
        write = slot_ids == cache_indices[s:s + 1]
        table = torch.where(write.reshape(slots, 1, 1), finals[s].reshape(1, dim, dstate), table)
    return y.to(torch.bfloat16), out_z, table
