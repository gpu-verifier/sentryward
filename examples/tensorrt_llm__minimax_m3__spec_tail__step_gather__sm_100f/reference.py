# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/spec/m3_step_gather.py
# (M3StepGather.reference at b0 = ids0 = d0 = 0 with destinations sized exactly, so every element is written)
import torch


def reference(new_tok, next_draft, lens, slots, ppi, T):
    s = slots.long()
    ids = new_tok[:, s].t().reshape(-1)
    draft = next_draft.index_select(0, s).reshape(-1)
    pos = lens.index_select(0, ppi.long())
    kv = lens.index_select(0, s) - T
    return ids, draft, pos, kv
