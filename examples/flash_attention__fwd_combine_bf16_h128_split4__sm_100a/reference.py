# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_fwd_combine.py#L555-L707
"""Split-KV combine: per (b, s, h) row, merge the split partial outputs by their log-sum-exp.

lse_max = max_s lse_s (0 in the exponent if -inf); w_s = exp2(lse_s*log2e - lse_max*log2e); sum = sum_s w_s;
lse = log(sum) + lse_max; w_s *= (0 if sum == 0 or sum is NaN else 1/sum); out = bf16(sum_s w_s * O_s) over splits with w_s > 0.
"""
import math
import torch

LOG2_E = math.log2(math.e)


def reference(out_partial, lse_partial):
    lse_max = torch.amax(lse_partial, dim=0)                      # (b, s, h)
    lse_max_cur = torch.where(lse_max == -math.inf, torch.zeros_like(lse_max), lse_max)
    w = torch.exp2(lse_partial * LOG2_E - (lse_max_cur * LOG2_E).unsqueeze(0))
    total = w.sum(dim=0)
    lse = torch.log(total) + lse_max
    bad = (total == 0.0) | (total != total)
    inv = torch.where(bad, torch.zeros_like(total), 1.0 / total)
    w = w * inv.unsqueeze(0)
    contrib = torch.where((w > 0.0).unsqueeze(-1), w.unsqueeze(-1) * out_partial, torch.zeros_like(out_partial))
    out = contrib.sum(dim=0)
    b, s, h = lse.shape
    return out.to(torch.bfloat16), lse.reshape(b, s * h)
