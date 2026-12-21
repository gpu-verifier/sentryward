# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/selectiveScan/selectiveScan.cu#L465-L594
# Mamba2 selective_state_update (single decode step): dA = exp(A * dt), state = state * dA + dt * B x, y = C . state + D x.
"""selective_scan_update (Mamba2, no z, non-paged): returns (out [8, 8192], new state [8, 128, 128, 64])."""
import torch

D, NS, H, G = 8192, 128, 128, 8
P = D // H


def reference(xBC, delta, A, Dw, dt_bias, state):
    bs = xBC.shape[0]
    x = xBC[:, :D].float().reshape(bs, H, P)
    b = xBC[:, D:D + G * NS].float().reshape(bs, G, 1, NS)
    cm = xBC[:, D + G * NS:D + 2 * G * NS].float().reshape(bs, G, 1, NS)
    dt = delta[:, -((H + 7) // 8 * 8):][:, :H].float() + dt_bias.float()[None, :]              # [bs, H]
    dt = torch.where(dt <= 20.0, torch.log(1.0 + torch.exp(dt)), dt)
    dA = torch.exp(A.float()[None, :] * dt)                                                     # [bs, H]
    s = state.float()                                                                           # [bs, H, N, P]
    dtg = dt.reshape(bs, G, H // G, 1)
    dBx = ((b * dtg).reshape(bs, H, NS)).unsqueeze(-1) * x.unsqueeze(2)                          # [bs, H, N, P]
    ns = s * dA.reshape(bs, H, 1, 1) + dBx
    cc = (cm * torch.ones_like(dtg)).reshape(bs, H, NS)                                         # C of the head's group
    y = (ns * cc.unsqueeze(-1)).sum(dim=2) + Dw.float().reshape(1, H, 1) * x                    # [bs, H, P]
    return y.reshape(bs, D).to(torch.bfloat16), ns.to(torch.bfloat16)
