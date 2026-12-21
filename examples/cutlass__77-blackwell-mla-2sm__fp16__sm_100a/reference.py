"""CUTLASS example 77 MLA decode kernel (f16, latent 512 + rope 64, split_kv = 4, unfused reduction): per-split partials.

Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/77_blackwell_fmha/kernel/sm100_fmha_mla_tma_warpspecialized.hpp
  L408-L415 (workspace: O_acc [B, H, split, D_latent], LSE_acc [B, split, H]), L1843-L1885 (O_acc = output_scale * acc / row_sum;
  LSE = log(row_sum) + softmax_scale * row_max), k_tile_per_cta = ceil_div(K / 128, split_kv).
Scores use the full 576-wide q . c (latent + rope); V is the latent part of the cache rows (absorbed MLA).
"""
import torch

LOG2E = 1.4426950408889634


def reference(q, c, softmax_scale, split_kv):
    b, h, d = q.shape
    keys = c.shape[1]
    latent = 512
    s = (q.float() @ c.float().transpose(-1, -2)).reshape(b, h, split_kv, keys // split_kv)   # [B, H, S, Ks]
    v = c[..., :latent].float().reshape(b, split_kv, keys // split_kv, latent)                # [B, S, Ks, DL]
    m = s.amax(dim=-1, keepdim=True)
    w = torch.exp2((s - m) * softmax_scale * LOG2E)
    row_sum = w.sum(dim=-1)                                                                   # [B, H, S]
    o = (w.unsqueeze(-2) @ v.unsqueeze(1)).squeeze(-2) / row_sum.unsqueeze(-1)                # [B, H, S, DL]
    lse = torch.log(row_sum) + softmax_scale * m.squeeze(-1)                                  # [B, H, S]
    return o, lse.transpose(1, 2)
