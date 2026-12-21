# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/flash_attention/example_mha_fwd_varlen.py (flashattn L27-L151, main L154-L200)
"""Variable-length MHA forward (non-causal): token t of Q_unpad belongs to sequence b with cu_seqlens_q[b] <= t <
cu_seqlens_q[b+1] and attends to the keys of the same sequence. batch 2, heads 4, dim 128, fp16."""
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


def _segment(cu, n):
    t = torch.arange(n, device=cu.device).reshape(n, 1)
    return (t >= cu[1:].reshape(1, -1)).to(torch.int32).sum(dim=1)

def reference(Q_unpad, K_unpad, V_unpad, cu_seqlens_q, cu_seqlens_k, scale_log2):
    tq, tk = Q_unpad.shape[0], K_unpad.shape[0]
    mask = _segment(cu_seqlens_q, tq).reshape(tq, 1) == _segment(cu_seqlens_k, tk).reshape(1, tk)
    q = Q_unpad.float().permute(1, 0, 2).unsqueeze(0)
    k = K_unpad.float().permute(1, 0, 2).unsqueeze(0)
    v = V_unpad.float().permute(1, 0, 2).unsqueeze(0)
    o, _ = _attn(q, k, v, scale_log2, mask=mask)
    return o.squeeze(0).permute(1, 0, 2).to(torch.float16)
