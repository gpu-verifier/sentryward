# Source (pinned): https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/mla/mla_dsv4_multishape.py
#   _reference_output L5722-L5749 (the "independent oracle" that check_correctness L5757-L5763 and
#   tests/test_mla_numerics.py gate the kernel against); prepare_data L5602-L5702 (operands of this row);
#   _multishape_setup L1668-L1778 (kernel arguments: scale_log2 = bmm1_scale * LOG2E, bmm2_scale; comp = swa when the
#   row has no compressed pool); row decode_h64_swa512_swa128_bf16_hnd L3399-L3420; SWA_TOPK = 128 L3365.
"""DeepSeek-V4 sparse MLA decode with attention sinks (TIRx mla_dsv4_multishape, row decode_h64_swa512_swa128_bf16_hnd).

Per query token t and head h, over the token's sparse index row (128 columns, all in the SWA pool for this row):
  active[t, c] = indices[t, c] >= 0 and c < lens[t]
  row[t, c]    = swa_flat[max(indices[t, c], 0)]                        (512 dims; MLA: the same row is key and value)
  w[t, h, c]   = active ? exp(bmm1_scale * q[t, h] . row[t, c]) : 0
  out[t, h]    = bmm2_scale * sum_c w row / (sum_c w + exp(sinks[h]))    (0 for a query with no active column)
This is upstream's softmax(scores) / (1 + exp(sink - lse)) followed by P V, written without the max/lse shift (the
shift cancels over ideal reals). exp(bmm1_scale * s) is written as exp2(scale_log2 * s) with the kernel's scale_log2
argument, which upstream's host computes as bmm1_scale * LOG2E (L1751); exp(sink) as exp2(sink * LOG2E) with LOG2E at
float32, the convention of the verified TIRx flash_mla_sparse_fwd reference (same repository). No running maximum, no
lazy-rescale threshold, no tiling: the result is the ideal operator value.
"""
import math

import torch

SWA_TOPK = 128                                                        # L3365
LOG2E = float(torch.tensor(math.log2(math.e), dtype=torch.float32))   # L66 LOG2E, as a float32 constant


def reference(query, swa_kv_cache, sparse_indices, sparse_topk_lens, sinks, scale_log2, bmm2_scale):
    # query [sum_q, H, 512] bf16; swa_kv_cache [pages, 1, page, 512] bf16 (HND); sparse_indices [sum_q, topk] int32;
    # sparse_topk_lens [sum_q] int32; sinks [H] float32; scale_log2, bmm2_scale: the kernel's float32 arguments.
    t, h, d = query.shape
    topk = sparse_indices.shape[1]
    if topk > SWA_TOPK:
        raise NotImplementedError("this row has no compressed pool: every column indexes the SWA pool")
    idx = sparse_indices.long()
    columns = torch.arange(topk, device=query.device)
    active = (idx >= 0) & (columns.unsqueeze(0) < sparse_topk_lens.long().unsqueeze(1))   # [t, topk]
    swa_rows = swa_kv_cache.reshape(-1, d)
    rows = swa_rows.index_select(0, torch.where(idx >= 0, idx, 0).reshape(-1)).reshape(t, topk, d).float()
    scores = (query.float() @ rows.transpose(-1, -2)) * scale_log2                         # [t, h, topk], log2 units
    weight = torch.where(active.unsqueeze(1), torch.exp2(scores), 0.0)
    total = weight.sum(dim=-1)                                                              # [t, h]
    sink = torch.exp2(sinks.float() * LOG2E).unsqueeze(0)                                   # [1, h]
    out = (weight @ rows) * bmm2_scale / (total + sink).unsqueeze(-1)
    return out.to(torch.bfloat16)
