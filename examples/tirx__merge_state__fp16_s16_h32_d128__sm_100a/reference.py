# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/cascade/merge_state.py (config fp16_s16_h32_d128)
"""TIRx port of flashinfer MergeStateKernel<8, fp16, fp16>: merge two attention states with base-2 LSE.

m = max(s_a, s_b), w_a = 2^(s_a - m), w_b = 2^(s_b - m), d = w_a + w_b,
v_merged = (w_a / d) * v_a + (w_b / d) * v_b (no d > 0 guard in the port), s_merged = log2(d) + m.
log2 is written as ln(d) / ln(2) with a symbolic ln(2), as in the corpus FlashInfer merge_state reference.
"""
import torch


def reference(v_a, s_a, v_b, s_b):
    sa, sb = s_a.float(), s_b.float()
    m = torch.maximum(sa, sb)
    wa = torch.exp2(sa - m)
    wb = torch.exp2(sb - m)
    d = wa + wb
    v = (wa / d).unsqueeze(-1) * v_a.float() + (wb / d).unsqueeze(-1) * v_b.float()
    ln2 = torch.log(torch.ones_like(d) * 2.0)
    return v.to(v_a.dtype), torch.log(d) / ln2 + m
