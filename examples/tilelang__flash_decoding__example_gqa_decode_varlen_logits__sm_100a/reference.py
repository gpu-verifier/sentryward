# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/flash_decoding/example_gqa_decode_varlen_logits.py (flashattn L38-L130, ref_attention L133-L166)
"""Varlen GQA decode with attention sinks and per-block max attention weights (no split): batch 1, 32 query heads,
8 KV heads, max_seqlen_kv 1024 (S has ceil(1024/128) = 8 block columns), dim 128, fp16.
Upstream semantics (ref_attention): logits = q.k / sqrt(D) over the keys cu_seqlens_k[b] <= t < cu_seqlens_k[b+1],
attn = exp(l) / (sum exp(l) + exp(sink_h)); Output = attn V; S[b, h, j] = max of attn over key block j (128 keys)."""
import torch


def reference(Q, K, V, cu_seqlens_k, s_aux, scale_log2, log2e):
    B, H, D = Q.shape
    T, Hk = K.shape[0], K.shape[1]
    g, nblk = H // Hk, 8
    t = torch.arange(T, device=Q.device)
    start = cu_seqlens_k[0]
    valid = (t >= start) & (t < cu_seqlens_k[1])                                   # batch 1
    q = Q.float().reshape(Hk, g, D)
    k = K.float().permute(1, 0, 2)                                                  # [Hk, T, D]
    v = V.float().permute(1, 0, 2)
    w = torch.exp2((q @ k.transpose(-1, -2)) * scale_log2)                          # [Hk, g, T]
    w = torch.where(valid.reshape(1, 1, T), w, torch.zeros_like(w))
    total = w.sum(dim=-1, keepdim=True) + torch.exp2(s_aux.reshape(Hk, g, 1) * log2e)
    p = w / total
    out = (p @ v).reshape(B, H, D)
    pos = t - start                                                                  # position inside the sequence
    blk = torch.where(valid, pos // 128, torch.zeros_like(pos) - 1)
    j = torch.arange(nblk, device=Q.device).reshape(nblk, 1)
    pb = torch.where((blk.reshape(1, T) == j).reshape(1, 1, nblk, T), p.unsqueeze(2), torch.zeros_like(p.unsqueeze(2)))
    S = pb.amax(dim=-1).reshape(B, H, nblk)
    return out.to(torch.float16), S.to(torch.float16)
