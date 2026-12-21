# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/flash_decoding/example_gqa_decode.py (flashattn split kernel L57-L165; ref_program)
"""GQA decode, split-KV stage (main_kernel of the module; the combine kernel is a separate launch).
batch 1, 32 query heads, 8 KV heads, kv 2048, dim 128, num_split 8 (heuristic config block_N 128, block_H 64,
num_stages 2, threads 128). Split s attends to keys [256 s, 256 s + 256) with mask[b, key, kv_head] != 0:
Output_partial[b, h, s, :] = sum_k w_k v_k / sum_k w_k, w_k = exp2(scale_log2 q.k) (fp16 workspace).
glse[b, h, s] = log2 sum_k w_k."""
import torch


def _log2(x):
    # log2(x) = ln(x) / ln(2)
    return torch.log(x) / torch.log(torch.ones_like(x) * 2.0)


def reference(Q, K, V, mask, scale_log2):
    B, H, D = Q.shape
    S, Hk = K.shape[1], K.shape[2]
    g, ns = H // Hk, 8
    q = Q.float().reshape(B, Hk, g, 1, D)
    k = K.float().permute(0, 2, 1, 3).reshape(B, Hk, 1, S, D)
    v = V.float().permute(0, 2, 1, 3).reshape(B, Hk, 1, S, D)
    w = torch.exp2((q @ k.transpose(-1, -2)) * scale_log2)                 # [B, Hk, g, 1, S]
    keep = (mask.permute(0, 2, 1) != 0).reshape(B, Hk, 1, 1, S)
    w = torch.where(keep, w, torch.zeros_like(w)).reshape(B, Hk, g, ns, S // ns)
    vs = v.reshape(B, Hk, 1, ns, S // ns, D)
    total = w.sum(dim=-1, keepdim=True)
    out = (w.unsqueeze(-2) @ vs).squeeze(-2) / total                        # [B, Hk, g, ns, D]
    return out.reshape(B, H, ns, D).to(torch.float16), _log2(total).reshape(B, H, ns).to(torch.float16)
