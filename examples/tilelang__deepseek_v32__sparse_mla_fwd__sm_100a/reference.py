# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_v32/sparse_mla_fwd.py (sparse_mla_fwd L18-L135, ref_sparse_mla_fwd_interface L191-L226)
"""DeepSeek-V3.2 sparse MLA forward (causal, kv_group 1): batch 1, seq 64, heads 128, dim 512 + tail 64, seq_kv 1024, top-k 512.
For query s, the attended keys are the listed indices j = Indices[b, s, 0, k] with j <= s (each list entry counts once);
O = sum w kv[j][:512] / sum w with w = exp2(scale_log2 * q . kv[j]), Lse = log2(sum w) (base-2 log-sum-exp),
scale_log2 = f32(576**-0.5 * 1.44269504) = 0x3D76384F (the kernel's constant)."""
import torch


def reference(Q, KV, Indices, scale_log2):
    b, S, H, Dq = Q.shape
    SK = KV.shape[1]
    idx = Indices[:, :, 0, :].long()                                   # [b, S, K]
    kv = KV[:, :, 0, :].float()                                        # [b, SK, 576]
    g = kv[0][torch.clamp(idx[0], 0, SK - 1)].unsqueeze(0)             # [b, S, K, 576]
    s = Q.float() @ g.transpose(-1, -2)                                # [b, S, H, K]
    valid = idx <= torch.arange(S, device=Q.device).view(1, S, 1)
    w = torch.where(valid.unsqueeze(2), torch.exp2(s * scale_log2), torch.zeros_like(s))
    tot = w.sum(dim=-1, keepdim=True)
    out = (w @ g[..., :512]) / tot
    return out.to(torch.bfloat16), torch.log(tot[..., 0]) / 0.6931471805599453  # log2
