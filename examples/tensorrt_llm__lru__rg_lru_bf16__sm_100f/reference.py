# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/lruKernel.cu#L31-L279
# RG-LRU (Griffin / RecurrentGemma): a_t = exp(-8 softplus(Lambda) * sigmoid(gate_a)), h_t = a_t h_{t-1} + sqrt(1 - a_t^2) (sigmoid(gate_x) x_t)
# (the first token of a sequence is not normalized), output h_t * gelu_tanh(y + y_bias).
"""RG-LRU over 2 padded sequences of 128 tokens, fused block-diagonal gate (per 256-channel head [gate_x | gate_a])."""
import torch

BS = 256


def sigmoid(v):
    return 1.0 / (1.0 + torch.exp(-v))


def reference(A, x, y, y_bias, gate, gate_bias):
    b, L, w = x.shape
    nh = w // BS
    a_param = A.float()
    c = -8.0 * torch.where(a_param <= 20.0, torch.log(1.0 + torch.exp(a_param)), a_param)          # [w]
    g = gate.reshape(b, L, nh, 2, BS)
    gb = gate_bias.reshape(nh, 2, BS)
    gx = (g[:, :, :, 0] + gb[:, 0]).reshape(b, L, w).float()        # bf16 add (rounded), as the kernel
    ga = (g[:, :, :, 1] + gb[:, 1]).reshape(b, L, w).float()
    yv = (y + y_bias).float()
    u = 0.7978845608028654 * yv * (1.0 + 0.044715 * yv * yv)
    e = torch.exp(-2.0 * u)
    yg = 0.5 * yv * (1.0 + (1.0 - e) / (1.0 + e))
    log_a = sigmoid(ga) * c
    a = torch.exp(log_a)
    nx = x.float() * sigmoid(gx)
    h = nx[:, 0]
    outs = [(yg[:, 0] * h).to(torch.bfloat16)]
    for t in range(1, L):
        h = a[:, t] * h + nx[:, t] * torch.sqrt(1.0 - torch.exp(2.0 * log_a[:, t]))
        outs.append((yg[:, t] * h).to(torch.bfloat16))
    return torch.stack(outs, dim=1), h
