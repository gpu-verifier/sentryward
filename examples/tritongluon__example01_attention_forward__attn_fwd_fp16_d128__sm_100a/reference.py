# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/examples/gluon/01-attention-forward.py
# test_op: ref_out = scaled_dot_product_attention(q, k, v, scale=sm_scale, is_causal=False); M (tri_m) is
# logsumexp(scores, -1) / ln(2) with scores = q k^T * sm_scale (the kernel stores m_i + log2(l_i) in the log2 domain).
# sm_scale = 0.5 (test value). Written without SDPA.
import math
import torch


def reference(q, k, v):
    s = (q.float() @ k.float().transpose(-1, -2)) * 0.5
    m = s.amax(dim=-1, keepdim=True)
    p = torch.exp(s - m)
    l = p.sum(dim=-1, keepdim=True)
    o = (p / l) @ v.float()
    lse = (m + torch.log(l))[..., 0] / math.log(2)
    return (o.to(torch.float16), lse)
