# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_mla/example_mla_decode.py (flashattn main_no_split L122-L182, ref_program L185-L216)
"""DeepSeek MLA decode (no split): batch 4, 128 query heads, 1 kv head, kv 1024, dim 512 + rope 64, fp16.
O = softmax((q.kv + q_pe.k_pe) / sqrt(576)) kv, with the kernel's base-2 scale constant
scale_log2 = f32(576**-0.5 * 1.44269504) = 0x3D76384F (exp2(scale_log2 * s) weights; the running maximum cancels)."""
import torch


def reference(Q, Q_pe, KV, K_pe, scale_log2):
    kv = KV[:, :, 0, :].float()          # [b, n, 512]
    kpe = K_pe[:, :, 0, :].float()       # [b, n, 64]
    s = Q.float() @ kv.transpose(1, 2) + Q_pe.float() @ kpe.transpose(1, 2)   # [b, h, n]
    w = torch.exp2(s * scale_log2)
    out = (w @ kv) / w.sum(dim=-1, keepdim=True)
    return out.to(torch.float16)
