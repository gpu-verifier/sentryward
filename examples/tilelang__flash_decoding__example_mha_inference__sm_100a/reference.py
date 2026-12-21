# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/flash_decoding/example_mha_inference.py (flashattn split kernel L15-L110)
"""MHA inference (split-KV prefill-style), split stage only: batch 1, seq_q 128, heads 32, kv 2048, dim 128,
num_split 4, non-causal. Output_partial[b, q, h, s, :] = attention of query q over keys [512 s, 512 s + 512)
(fp16 workspace); glse[b, h, s, q] = log2 of the split's weight sum."""
import torch


def _log2(x):
    # log2(x) = ln(x) / ln(2)
    return torch.log(x) / torch.log(torch.ones_like(x) * 2.0)


def reference(Q, K, V, scale_log2):
    B, Sq, H, D = Q.shape
    Sk, ns = K.shape[1], 4
    q = Q.float().permute(0, 2, 1, 3).unsqueeze(2)                              # [B, H, 1, Sq, D]
    k = K.float().permute(0, 2, 1, 3).reshape(B, H, ns, Sk // ns, D)
    v = V.float().permute(0, 2, 1, 3).reshape(B, H, ns, Sk // ns, D)
    w = torch.exp2((q @ k.transpose(-1, -2)) * scale_log2)                      # [B, H, ns, Sq, Sk/ns]
    total = w.sum(dim=-1, keepdim=True)
    out = (w @ v) / total                                                         # [B, H, ns, Sq, D]
    return out.permute(0, 3, 1, 2, 4).to(torch.float16), _log2(total).squeeze(-1).to(torch.float16)
