# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/cascade.cuh#L378-L475
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/state.cuh
"""PersistentVariableLengthMergeStatesKernel: merge the states [indptr[p], indptr[p+1]) of each position p.

V: [total_states, num_heads, head_dim] bf16, S: [total_states, num_heads] f32 base-2 LSE.
indptr = 0, 2, ..., 64 (two states per position, fixed by the input), so states 2p and 2p+1 belong to position p.
    m = max_i s_i, w_i = 2^(s_i - m), d = sum_i w_i
    v_merged = sum_i w_i v_i / d (d > 0 guard), s_merged = m + log2(d)
"""
import torch


def reference(V, S):
    total, heads, dim = V.shape
    per = 2
    s = S.float().reshape(total // per, per, heads)
    v = V.float().reshape(total // per, per, heads, dim)
    m = s.amax(dim=1, keepdim=True)
    w = torch.exp2(s - m)
    d = w.sum(dim=1)
    o = (w.unsqueeze(-1) * v).sum(dim=1)
    scale = torch.where(d > 0, 1.0 / d, 0.0)
    ln2 = torch.log(torch.ones_like(d) * 2.0)
    return (o * scale.unsqueeze(-1)).to(torch.bfloat16), m.squeeze(1) + torch.log(d) / ln2
