# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/06-fused-attention.py
"""Triton tutorial 06 _attn_fwd, causal: scores in log2 units s = (q k^T) * qk_scale with qk_scale = sm_scale * 1.44269504 (f32,
as the kernel), p = exp2(s - rowmax) on keys j <= i (upstream test masks with -inf), o = (fp16(p) @ v) / rowsum(p) stored as fp16,
The kernel's second output M = rowmax + log2(rowsum) is not compared.log2
(log(l) / ln 2 would not be exact in ideal-real semantics).
"""
import struct

import torch


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def reference(q, k, v, sm_scale):
    qk_scale = _f32(_f32(sm_scale) * _f32(1.44269504))       # kernel: qk_scale = sm_scale; qk_scale *= 1.44269504 (f32)
    s = (q.float() @ k.float().transpose(-1, -2)) * qk_scale
    n = q.shape[-2]
    row = torch.arange(n, device=q.device).unsqueeze(-1)
    col = torch.arange(n, device=q.device).unsqueeze(0)
    s = torch.where(col <= row, s, float("-inf"))
    m = s.amax(dim=-1, keepdim=True)
    p = torch.exp2(s - m)
    l = p.sum(dim=-1, keepdim=True)
    o = (p.to(torch.float16).float() @ v.float()) / l
    return o.to(torch.float16)
