# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/cudnn/bsa/block_sparse_attention_forward_combine_sm100_blk64.py
# (_oracle; port of cuDNN Frontend bsa_fwd_combine.py @ aded990). Split-KV attention combine in real-valued form.
"""out[b, q, h] = bf16(sum_s w_s o_s / sum_s w_s), lse[b, q, h] = log(sum_s w_s) + m, with m = max_s lse_s and w_s = exp(lse_s - m)."""
import torch


def reference(o_partial, lse_partial):
    B, S, H, Q, D = o_partial.shape
    lse = lse_partial.float().permute(0, 3, 2, 1)                 # [B, Q, H, S]
    part = o_partial.float().permute(0, 3, 2, 1, 4)               # [B, Q, H, S, D]
    m = lse.amax(dim=-1)
    w = torch.exp(lse - m.unsqueeze(-1))
    den = w.sum(dim=-1)
    out = (part * w.unsqueeze(-1)).sum(dim=-2) / den.unsqueeze(-1)
    return out.to(torch.bfloat16), torch.log(den) + m
