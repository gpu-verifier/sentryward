# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/msa/sparse_atten_fwd_combine.py
# (port of MSA python/fmha_sm100/cute/src/sm100/fwd/combine.py @ 80434d7f, SparseAttentionForwardCombine).
# Merge per-split partials: for row (q, h), splits s < split_counts[q, h // qhead_per_kv] are live. lse_out = m + ln(sum_s
# exp(lse_s - m)) with m = max lse_s; o_out = bf16(sum_s exp(lse_s - lse_out) * o_partial[s]) written in real head-dim
# order: o_partial columns are in the forward's fp32 STG.128 fake order, real(f) = (f & ~15) + ((f & 3) >> 1) * 8
# + ((f & 15) >> 2) * 2 + (f & 1) (stg128_fake_col_to_real_col).
import torch


def reference(o_partial, lse_partial, split_counts, cu_seqlens):
    topk, tq, hq, d = o_partial.shape
    hkv = split_counts.shape[1]
    g = hq // hkv
    n = torch.cat([split_counts[:, h // g:h // g + 1] for h in range(hq)], dim=1)   # head h uses kv head h // g
    s = torch.arange(topk, device=lse_partial.device).view(topk, 1, 1)
    live = s < n.unsqueeze(0)
    lse = torch.where(live, lse_partial, float("-inf"))
    m = lse.amax(dim=0)
    w = torch.where(live, torch.exp(lse - m), 0.0)
    total = w.sum(dim=0)
    lse_out = m + torch.log(total)
    o = (w.unsqueeze(-1) * o_partial).sum(dim=0) / total.unsqueeze(-1)
    # fake column f = 16 nt + 4 lane + 2 group + elem  ->  real = 16 nt + 8 group + 2 lane + elem
    o = o.reshape(tq, hq, d // 16, 4, 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(tq, hq, d)
    return o.to(torch.bfloat16), lse_out
