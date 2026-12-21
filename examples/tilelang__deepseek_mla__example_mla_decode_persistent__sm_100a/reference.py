# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_mla/example_mla_decode_persistent.py (flashattn main_split_persistent L27-L133, ref_program)
"""Persistent split-KV MLA decode (num_split 2, split pass, grid sync, combine pass): batch 64, 128 heads, kv 1024, dim 512 + 64.
The operator is O = softmax((q.kv + q_pe.k_pe) / sqrt(576)) kv (upstream ref_program); the kernel's base-2 scale constant
scale_log2 = f32(576**-0.5 * 1.44269504) = 0x3D76384F. The split partials (glse, Output_partial) are workspace."""
import torch


def reference(Q, Q_pe, KV, K_pe, scale_log2):
    kv = KV[:, :, 0, :].float()
    kpe = K_pe[:, :, 0, :].float()
    s = Q.float() @ kv.transpose(1, 2) + Q_pe.float() @ kpe.transpose(1, 2)
    w = torch.exp2(s * scale_log2)
    out = (w @ kv) / w.sum(dim=-1, keepdim=True)
    return out.to(torch.float16)
