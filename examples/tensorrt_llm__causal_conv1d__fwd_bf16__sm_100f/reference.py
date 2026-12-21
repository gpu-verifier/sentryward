# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/causalConv1d/causalConv1d.cu#L626-L962
# Op/reference semantics: causal_conv1d_fn (tensorrt_llm/_torch/modules/mamba/causal_conv1d.py) = width-4 causal depthwise conv + SiLU,
# conv state of the slot <- last width-1 inputs.
"""Prefill causal conv1d (one sequence, no initial state) with conv-state update of slot cache_indices[0]."""
import torch


def reference(x, weight, bias, conv_states, cache_indices):
    t, c = x.shape
    nslot = conv_states.shape[0]
    xf = x.float()
    ext = torch.cat([torch.zeros(3, c, dtype=torch.float32, device=x.device), xf], dim=0)   # [t + 3, c]
    w = weight.float()
    v = (bias.float() + ext[0:t] * w[:, 0] + ext[1:t + 1] * w[:, 1] + ext[2:t + 2] * w[:, 2] + ext[3:t + 3] * w[:, 3])
    out = v / (1.0 + torch.exp(-v))
    tail = ext[t:t + 3].transpose(0, 1).reshape(1, c, 3)                                      # x[t-3:t], exact in f32
    slot_ids = torch.arange(nslot, device=x.device).reshape(nslot, 1, 1)
    state = torch.where(cache_indices.reshape(1, 1, 1) == slot_ids, tail, conv_states.float())
    return out.to(torch.bfloat16), state.to(torch.bfloat16)
