# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/qwen4_exp/hc_up_gate_mix.cu (header);
#         vllm/models/qwen4_exp/nvidia/hyperconnection.py (unfused F.linear + hc_gate_mix chain)
"""Qwen4-exp HyperConnection up projection + gate mix:
out[m, c] = (1 / HC) * sum_s sigmoid(lowrank[m] . w_up[s*H + c]) * xn[m, s*H + c], HC = 4, H = 2560, gate kept in fp32."""
import torch


def reference(lowrank, w_up, xn):
    m, r = lowrank.shape
    hc, h = 4, w_up.shape[0] // 4
    gate = torch.matmul(lowrank.float(), w_up.float().t())               # [M, HC*H]
    sig = 1.0 / (1.0 + torch.exp(-gate))
    mix = (sig * xn.float()).reshape(m, hc, h).sum(dim=1) / hc
    return mix.to(torch.bfloat16)
