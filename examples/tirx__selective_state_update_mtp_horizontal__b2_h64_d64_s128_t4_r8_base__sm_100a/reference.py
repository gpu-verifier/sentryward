# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_horizontal.py
# (oracle: flashinfer selective_state_update, algorithm "horizontal"; MTP: per token step, state = exp(A * dt) * state + dt * x B^T,
# y = state C + D x; the final state is stored to slot state_indices[b]; thresholded softplus include/flashinfer/mamba/common.cuh).
# No z; head h uses group h // (H / G).
import torch


def reference(state, x, dt, dt_bias, matrix_a, matrix_b, matrix_c, d_weight, state_indices):
    batch, T, H, P = x.shape
    slots, _, _, N = state.shape
    G = matrix_b.shape[2]
    R = H // G
    s = torch.index_select(state, 0, state_indices).float().reshape(batch, G, R, P, N)
    outs = []
    for t in range(T):
        d = dt[:, t].float() + dt_bias.float()[None, :]                       # [b, H]
        d = torch.where(d <= 20.0, torch.log(1.0 + torch.exp(d)), d)
        decay = torch.exp(matrix_a.float()[None, :] * d).reshape(batch, G, R, 1, 1)
        xt = x[:, t].float().reshape(batch, G, R, P)
        dx = d.reshape(batch, G, R, 1) * xt
        bt = matrix_b[:, t].float().reshape(batch, G, 1, 1, N)
        ct = matrix_c[:, t].float().reshape(batch, G, 1, 1, N)
        s = s * decay + dx[..., None] * bt
        y = (s * ct).sum(dim=-1) + d_weight.float().reshape(1, G, R, 1) * xt
        outs.append(y.reshape(batch, H, P).to(x.dtype))
    output = torch.stack(outs, dim=1)                                          # [b, T, H, P]
    stored = s.reshape(batch, H, P, N).to(state.dtype)
    slot_ids = torch.arange(slots, device=state.device)
    result = state.clone()
    for b in range(batch):
        result = torch.where((slot_ids == state_indices[b]).reshape(slots, 1, 1, 1), stored[b], result)
    return output, result
