# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/mamba2MTPSSMCache/mamba2MTPSSMCacheKernel.cuh#L305-L470
# Mamba2 selective_state_update over cache_steps tokens (MTP), caching the state after every step (FlashInfer/Triton
# selective_state_update with intermediate states, tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py target-verify path).
"""Linear MTP SSM update: outputs out [bs, T, H, P] and the intermediate-state pool with slots inter_indices[b] rewritten."""
import torch


def reference(state, x, dt, A, B, C, inter, D, dt_bias, ssm_batch_indices, inter_indices):
    bs, T, H, P = x.shape
    nis = inter.shape[0]
    s = state.index_select(0, ssm_batch_indices.long()).float()                 # [bs, H, P, N]
    d = dt.float() + dt_bias.float().reshape(1, 1, H)
    d = torch.where(d <= 20.0, torch.log(1.0 + torch.exp(d)), d)                  # [bs, T, H]
    outs, steps = [], []
    for t in range(T):
        dA = torch.exp(A.float().reshape(1, H) * d[:, t])                        # [bs, H]
        xdt = x[:, t].float() * d[:, t].reshape(bs, H, 1)                         # [bs, H, P]
        s = s * dA.reshape(bs, H, 1, 1) + B[:, t].float().reshape(bs, 1, 1, -1) * xdt.unsqueeze(-1)
        steps.append(s.to(torch.bfloat16))
        o = (s * C[:, t].float().reshape(bs, 1, 1, -1)).sum(dim=-1) + D.float().reshape(1, H, 1) * x[:, t].float()
        outs.append(o.to(torch.bfloat16))
    out = torch.stack(outs, dim=1)                                               # [bs, T, H, P]
    new = torch.stack(steps, dim=1)                                              # [bs, T, H, P, N]
    slots = torch.arange(nis, device=x.device)
    result = inter
    for b in range(bs):
        hit = (inter_indices[b:b + 1].reshape(1, 1, 1, 1, 1) == slots.reshape(nis, 1, 1, 1, 1))
        result = torch.where(hit, new[b:b + 1], result)
    return out, result
