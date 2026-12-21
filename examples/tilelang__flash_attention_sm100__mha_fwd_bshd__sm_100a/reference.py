# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/flash_attention_sm100/mha_fwd_bshd.py (flashattn_wasp L177-L362, ref_program L366-)
"""Blackwell warp-specialized MHA forward (variant wasp, the argparse default), batch 1 heads 16 seq 1024 dim 128, bf16."""
import torch

def _attn(q, k, v, scale_log2, mask=None, sink=None):
    """q [B, Hq, Sq, D], k/v [B, Hk, Sk, D] (float). GQA: query head h uses kv head h // (Hq // Hk).
    exp2(scale_log2 * q.k) weights; the running row maximum of the kernel cancels under ideal-real semantics."""
    B, Hq, Sq, D = q.shape
    Hk = k.shape[1]
    g = Hq // Hk
    q5 = q.reshape(B, Hk, g, Sq, D)
    s = (q5 @ k.unsqueeze(2).transpose(-1, -2)) * scale_log2
    w = torch.exp2(s)
    if mask is not None:
        w = torch.where(mask, w, torch.zeros_like(w))
    total = w.sum(dim=-1, keepdim=True)
    if sink is not None:
        total = total + sink
    out = (w @ v.unsqueeze(2)) / total
    return out.reshape(B, Hq, Sq, v.shape[-1]), total.reshape(B, Hq, Sq)


def reference(Q, K, V, scale_log2):
    # Q [B, S, Hq, D], K/V [B, S, Hk, D] (BSHD); O = softmax(Q K^T / sqrt(D)) V per head, cast to bfloat16
    o, _ = _attn(Q.float().permute(0, 2, 1, 3), K.float().permute(0, 2, 1, 3), V.float().permute(0, 2, 1, 3), scale_log2)
    return o.permute(0, 2, 1, 3).to(torch.bfloat16)
