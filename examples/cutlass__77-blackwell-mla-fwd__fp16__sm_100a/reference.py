"""CUTLASS example 77 MLA prefill FMHA (f16, d_qk 192, d_vo 128, causal): O = softmax(scale * Q K^T) V and LSE.

Sources (CUTLASS af951046cd9cac9301d8e3e90863fd8d7edc9fa9, examples/77_blackwell_fmha/):
  reference/fmha_fwd_reference.hpp (example reference: masked scores, O = sum / row_sum, LSE = log(sum) + scale * max)
  collective/fmha_fusion.hpp CausalMask (s_q == s_k: key > query masked)
  collective/sm100_fmha_mla_fwd_mainloop_tma_warpspecialized.hpp (P = exp2(S * scale_log2 - max * scale_log2), O scaled by
    scale_output / row_sum)
q, k [B, S, H, 192]; v [B, S, H, 128]; returns O [B, S, H, 128] f16 and LSE [B, H, S] f32.
"""
import torch


def reference(q, k, v, scale_softmax, scale_softmax_log2, scale_output):
    qf, kf, vf = q.float().permute(0, 2, 1, 3), k.float().permute(0, 2, 1, 3), v.float().permute(0, 2, 1, 3)
    s = qf @ kf.transpose(-1, -2)                                        # [B, H, SQ, SK]
    sq, sk = s.shape[-2], s.shape[-1]
    keep = torch.arange(sk, device=q.device).reshape(1, sk) <= torch.arange(sq, device=q.device).reshape(sq, 1)
    s = torch.where(keep, s, float('-inf'))
    row_max = s.amax(dim=-1, keepdim=True)
    p = torch.exp2(s * scale_softmax_log2 - row_max * scale_softmax_log2)
    row_sum = p.sum(dim=-1, keepdim=True)
    o = (p @ vf) * scale_output / row_sum                                # [B, H, SQ, DV]
    lse = torch.log(row_sum.squeeze(-1)) + scale_softmax * row_max.squeeze(-1)
    return o.permute(0, 2, 1, 3).to(torch.float16), lse
