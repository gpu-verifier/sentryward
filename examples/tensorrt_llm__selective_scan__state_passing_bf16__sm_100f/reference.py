# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/selectiveScan/statepassing.h#L40-L211
# Mamba2 SSD _state_passing_fwd without initial states: chunk-start states and the final state.
"""state_passing: S_0 = 0, Os_c = bf16(S_c), S_{c+1} = exp(dA_c[Q-1]) S_c + St_c, Fs = bf16(S_C)."""
import torch

B, C = 2, 2


def reference(St, dA):
    _, H, N, P = St.shape
    st = St.float().reshape(B, C, H, N, P)
    decay = torch.exp(dA.float().reshape(B, C, H, -1)[:, :, :, -1])                     # [B, C, H]
    s = torch.zeros_like(st[:, 0])
    starts = []
    for ci in range(C):
        starts.append(s)
        s = decay[:, ci].reshape(B, H, 1, 1) * s + st[:, ci]
    os_ = torch.stack(starts, dim=1).reshape(B * C, H, N, P)
    return os_.to(torch.bfloat16), s.to(torch.bfloat16)
