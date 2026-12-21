"""FlashMLA SM100 dense prefill forward (CUTLASS FMHA, MLA mainloop), bf16, d_qk 192 / d_v 128, causal, non-varlen.

Source (FlashMLA 395cb3afbb331fef7b1b21e9340861b9436b42d8):
  csrc/cuda_kernels/sm100/prefill/dense/collective/sm100_fmha_mla_fwd_mainloop_tma_warpspecialized.hpp:1080-1131
    (O = scale_output / row_sum * acc, LSE = fast_log(row_sum) + scale_softmax * row_max: natural-log LSE),
    softmax with exp2 and scale_softmax_log2; collective/fmha_fusion.hpp CausalMask (s_q = s_k, so key j <= query i);
  tests/test_fmha_sm100.py (reference attention with causal mask, LSE).
The running maximum cancels in exact arithmetic; scores use the kernel's scale_softmax_log2 with exp2, so
exp2(s * scale_log2) = exp(s * scale) and ln(sum) is the natural-log LSE.
"""
import torch


def reference(Q, K, V, scale_softmax_log2, scale_output):
    # Q, K: [s, h, 192] bf16; V: [s, h, 128] bf16 (b = 1, h = h_k)
    s = Q.shape[0]
    q = Q.float().permute(1, 0, 2)                      # [h, s, 192]
    k = K.float().permute(1, 0, 2)
    v = V.float().permute(1, 0, 2)                      # [h, s, 128]
    i = torch.arange(s, device=Q.device).reshape(s, 1)
    j = torch.arange(s, device=Q.device).reshape(1, s)
    causal = (j <= i).unsqueeze(0)                      # [1, s, s]
    weight = torch.where(causal, torch.exp2((q @ k.transpose(-1, -2)) * scale_softmax_log2), 0.0)
    total = weight.sum(dim=-1)                          # [h, s]
    out = (weight @ v) * (scale_output / total).unsqueeze(-1)
    lse = torch.log(total)                              # [h, s]  (LSE column-major [total_q, h])
    return out.permute(1, 0, 2).to(torch.bfloat16), lse
