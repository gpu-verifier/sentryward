# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute_ext/blackwell/attention/gqa_decode_opt.py
# Reference check (L2063-L2067): O = F.scaled_dot_product_attention(Q.unsqueeze(2), K, V, enable_gqa=True).squeeze(2),
# default scale 1/sqrt(d). Query head h uses KV head h // (h_q / h_k). The kernel receives scale * log2(e). batch 1.
import math
import torch

LOG2E = math.log2(math.e)


def reference(Q, K, V, scale_log2e):
    hq, hk = Q.shape[0], K.shape[0]
    g = hq // hk
    q = Q.float().reshape(hk, g, -1)                       # [hk, g, d]
    s = torch.matmul(q, K.float().transpose(1, 2)) * (scale_log2e / LOG2E)   # [hk, g, s]
    m = s.amax(dim=-1, keepdim=True)
    e = torch.exp(s - m)
    p = e / e.sum(dim=-1, keepdim=True)
    o = torch.matmul(p, V.float())                         # [hk, g, d]
    return o.reshape(hq, -1).to(torch.bfloat16)
