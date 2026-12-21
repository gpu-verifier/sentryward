# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/attention_sink/example_mha_sink_fwd_bhsd.py (flashattn L35-L140, ref_program L143-L190)
"""Causal MHA forward with per-head attention sinks (gpt-oss), BHSD, batch 2 heads 4 seq 512 dim 128, fp16.
O = sum_k exp(s_k) v_k / (sum_k exp(s_k) + exp(sink_h)), s = q.k / sqrt(D), causal (seq_q == seq_kv)."""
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


def reference(Q, K, V, Sinks, scale_log2, log2e):
    S = Q.shape[2]
    qi = torch.arange(S, device=Q.device).reshape(S, 1)
    ki = torch.arange(S, device=Q.device).reshape(1, S)
    mask = ki <= qi
    sink = torch.exp2(Sinks.float() * log2e).reshape(1, -1, 1, 1, 1)
    o, _ = _attn(Q.float(), K.float(), V.float(), scale_log2, mask=mask, sink=sink)
    return o.to(torch.float16)
