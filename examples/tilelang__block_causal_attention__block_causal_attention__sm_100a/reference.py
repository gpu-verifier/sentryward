# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/block_causal_attention/block_causal_attention.py (_fwd_template L43-L145, _dllm_mask/block_causal_attention_ref L417-L449)
"""dLLM block-causal attention forward, dllm_block 1 (the first case of test_block_causal_attention_all_block_sizes):
noisy half [0, S/2) attends to its own block (diagonal) and strictly earlier clean blocks; clean half attends causally
to clean blocks. Output = softmax(QK^T/sqrt(64), mask) V (fp16); LSE = log2 sum_k exp2(scale_log2 * q.k) over the
mask (the base-2 log-sum-exp the forward saves for the backward kernels). log2 is written as ln / ln 2."""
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


def _dllm_mask(S, blk, device):
    half = S // 2
    pos = torch.arange(S, device=device)
    q_abs = pos.reshape(S, 1)
    k_abs = pos.reshape(1, S)
    q_clean = q_abs >= half
    k_clean = k_abs >= half
    q_noisy = q_abs < half
    k_noisy = k_abs < half
    q_block = torch.where(q_clean, q_abs - half, q_abs) // blk
    k_block = torch.where(k_clean, k_abs - half, k_abs) // blk
    diag = (q_block == k_block) & q_noisy & k_noisy
    offset = (q_block > k_block) & q_noisy & k_clean
    clean = (q_block >= k_block) & q_clean & k_clean
    return diag | offset | clean

def reference(Q, K, V, scale_log2):
    S = Q.shape[1]
    mask = _dllm_mask(S, 1, Q.device)
    o, total = _attn(Q.float().permute(0, 2, 1, 3), K.float().permute(0, 2, 1, 3), V.float().permute(0, 2, 1, 3),
                     scale_log2, mask=mask)
    return o.permute(0, 2, 1, 3).to(torch.float16), torch.log(total) / torch.log(torch.ones_like(total) * 2.0)
