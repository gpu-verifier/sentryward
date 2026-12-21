# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/cute_dsl/causal_conv1d.py
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/mamba/causal_conv1d.py
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/mamba/test_causal_conv1d.py#L44-L82
"""Width-4 causal depthwise conv1d + SiLU over packed sequences (prefill), updating conv_state in place.

Per sequence j (rows begin..end, fixed cu_seqlens of the input), slot s = cache_indices[j]:
  ext = cat(history.T, x[begin:end])  with history = conv_state[s, :, 0:3] if has_initial_state[j] else 0
  out[begin + t] = silu(bias + sum_k ext[t + k] * w[:, k])      (float, rounded to bf16)
  conv_state[s, :, 0:3] = ext[-3:].T                             (raw bf16 values)
Slots not named by cache_indices keep their contents. The lengths and flags below mirror the input's
fixed shape arrays (test_prefill_matches_references' _reference).
"""
import torch

LENGTHS = [1, 2, 3, 17, 35, 470, 496, 1024]
INITIAL = [True, False, True, False, True, False, True, False]


def reference(x, weight, conv_state, cache_indices, bias):
    slots_total, channels, _ = conv_state.shape
    w = weight.float()
    b = bias.float()
    outputs = []
    state = conv_state.float()
    slot_ids = torch.arange(slots_total, device=x.device).reshape(slots_total, 1, 1)
    begin = 0
    for j, length in enumerate(LENGTHS):
        rows = x[begin:begin + length].float()                              # [L, C]
        slot = cache_indices[j:j + 1]
        if INITIAL[j]:
            history = conv_state.index_select(0, slot.long()).reshape(channels, 3).float().transpose(0, 1)
        else:
            history = torch.zeros(3, channels, dtype=torch.float32, device=x.device)
        ext = torch.cat([history, rows], dim=0)                             # [L + 3, C]
        value = (b + ext[0:length] * w[:, 0] + ext[1:length + 1] * w[:, 1]
                 + ext[2:length + 2] * w[:, 2] + ext[3:length + 3] * w[:, 3])
        outputs.append(value / (1.0 + torch.exp(-value)))
        tail = ext[length:length + 3].transpose(0, 1).reshape(1, channels, 3)
        state = torch.where(slot.reshape(1, 1, 1) == slot_ids, tail, state)
        begin += length
    out = torch.cat(outputs, dim=0)
    return out.to(torch.bfloat16), state.to(torch.bfloat16)
