# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/blocksparse_attention/example_tilelang_block_sparse_attn.py (blocksparse_flashattn L40-L130, test_topk_sparse_attention L133-L172)
"""Causal block-sparse attention: key block kb is visited by query block qb when BlockSparseMask[b, h, qb, kb];
inside visited blocks the causal mask applies. B 1, H 1, S 256, D 64, 64x64 blocks, fp16."""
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


def reference(Q, K, V, BlockSparseMask, scale_log2):
    S = Q.shape[2]
    qi = torch.arange(S, device=Q.device)
    ki = torch.arange(S, device=Q.device)
    blk = BlockSparseMask[:, :, qi // 64, :][:, :, :, ki // 64]          # [B, H, S, S]
    causal = ki.reshape(1, S) <= qi.reshape(S, 1)
    mask = (blk & causal).unsqueeze(2)                                    # [B, H, 1, S, S] (Hk = H)
    o, _ = _attn(Q.float(), K.float(), V.float(), scale_log2, mask=mask)
    return o.to(torch.float16)
