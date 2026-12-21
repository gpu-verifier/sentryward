# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/cascade.cuh#L224-L268
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/state.cuh
"""MergeStatesKernel<8, bf16, bf16>: merge num_index_sets attention states per (position, head).

V: [seq_len, num_index_sets, num_heads, head_dim] bf16; S: [seq_len, num_index_sets, num_heads] f32 base-2 LSE.
Semantics (flashinfer.merge_states docstring; state_t in state.cuh):
    m        = max_i s_i
    w_i      = 2^(s_i - m),  d = sum_i w_i
    v_merged = sum_i w_i v_i / d       (d > 0 guard, as state_t::normalize)
    s_merged = m + log2(d)
log2 is ln(d) / ln(2) with a symbolic ln(2), as in the corpus merge_state reference.
"""
import torch


def reference(V, S):
    s = S.float()                                       # [n, k, h]
    m = s.amax(dim=1, keepdim=True)                     # [n, 1, h]
    w = torch.exp2(s - m)                               # [n, k, h]
    d = w.sum(dim=1)                                    # [n, h]
    o = (w.unsqueeze(-1) * V.float()).sum(dim=1)        # [n, h, d]
    scale = torch.where(d > 0, 1.0 / d, 0.0)
    v_merged = o * scale.unsqueeze(-1)
    ln2 = torch.log(torch.ones_like(d) * 2.0)
    s_merged = m.squeeze(1) + torch.log(d) / ln2
    return v_merged.to(torch.bfloat16), s_merged
