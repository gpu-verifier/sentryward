# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/norm/fused_qk_rmsnorm_rope.cuh
"""FlashInfer fused_qk_rmsnorm_rope (WAN 2.2 3-D RoPE), NeoX mode, bf16 output, no YaRN.

Per token t (row of qkv = [q (24x128) | k | v]):
  q/k: y = bf16(x * rsqrt(sum(x^2) / 3072 + eps) * w)    (RMSNorm across all heads, rounded to bf16 as the kernel does)
       for head dim d: j = d mod 64, axis = w if 2j >= 86, h if 2j >= 44, else t (frame/height/width channel split 44/42/42),
       theta = pos_axis(t) * freq_table[j], out[d] = y[d] cos(theta) + rot(y)[d] sin(theta),
       rot(y) = [-y[64:], y[:64]];  output rounded to bf16.
  v:   copy.
Positions: s = t mod seq_len (120), pos_t = s // (pph*ppw), pos_h = (s % 24) // ppw, pos_w = s % ppw, (ppf, pph, ppw) = (5, 6, 4).
Test reference: tests/norm/test_fused_qk_rmsnorm_rope.py (apply_rotary_emb_neox with the kernel's frequency index mapping).
freq_table is the launcher's frequency table and is taken from the kernel input.
"""
import torch

T, H, D, HID, PPH, PPW, SEQ = 120, 24, 128, 3072, 6, 4, 120


def _norm(x, w, eps):
    xf = x.float()
    r = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) / HID + eps)
    return (xf * r * w.float()).to(torch.bfloat16).float().reshape(T, H, D)


def reference(qkv, q_weight, k_weight, freq_table, eps):
    q = qkv[:, :HID]
    k = qkv[:, HID:2 * HID]
    v = qkv[:, 2 * HID:].reshape(T, H, D)
    s = torch.arange(T, device=qkv.device) % SEQ
    pos = torch.stack([s // (PPH * PPW), (s % (PPH * PPW)) // PPW, s % PPW], dim=-1)    # [T, 3]
    j = torch.arange(D, device=qkv.device) % (D // 2)
    axis = torch.where(2 * j >= 86, 2, torch.where(2 * j >= 44, 1, 0))
    theta = pos[:, axis].float() * freq_table[j].unsqueeze(0)                             # [T, D]
    cos = theta.cos().unsqueeze(1)
    sin = theta.sin().unsqueeze(1)

    def rope(y):
        rot = torch.cat([-y[..., D // 2:], y[..., :D // 2]], dim=-1)
        return (y * cos + rot * sin).to(torch.bfloat16)

    return rope(_norm(q, q_weight, eps)), rope(_norm(k, k_weight, eps)), v.clone()
