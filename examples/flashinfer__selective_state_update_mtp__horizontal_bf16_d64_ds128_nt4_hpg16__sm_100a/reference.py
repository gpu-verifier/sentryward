# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/mamba/kernel_selective_state_update_mtp_horizontal.cuh
# (MTP selective state update: per token step, state = exp(A * dt) * state + dt * x B^T, y = state C + D x; the final state
# is stored to slot state_batch_indices[b]; thresholded softplus include/flashinfer/mamba/common.cuh). No z, ngroups 1.
import torch


def reference(state, x, dt, dt_bias, A, Bm, Cm, D, state_batch_indices):
    batch, T, H, P = x.shape
    slots = state.shape[0]
    s = torch.index_select(state, 0, state_batch_indices).float()           # [b, H, P, N]
    outs = []
    for t in range(T):
        d = dt[:, t].float() + dt_bias.float()[None, :]                     # [b, H]
        d = torch.where(d <= 20.0, torch.log(1.0 + torch.exp(d)), d)
        decay = torch.exp(A.float()[None, :] * d)
        xt = x[:, t].float()                                                 # [b, H, P]
        bt = Bm[:, t, 0].float()                                             # [b, N]
        ct = Cm[:, t, 0].float()
        s = s * decay[:, :, None, None] + (d[:, :, None] * xt)[..., None] * bt[:, None, None, :]
        y = (s * ct[:, None, None, :]).sum(dim=-1) + D.float()[None, :, None] * xt
        outs.append(y.to(x.dtype))
    output = torch.stack(outs, dim=1)                                        # [b, T, H, P]
    stored = s.to(state.dtype)
    slot_ids = torch.arange(slots, device=state.device)
    result = state.clone()
    for b in range(batch):
        result = torch.where((slot_ids == state_batch_indices[b]).reshape(slots, 1, 1, 1), stored[b], result)
    return output, result
