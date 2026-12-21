# Source (pinned mlc-ai/TIRx-kernels 16f05fc1dd50d4646b8790f3365f251216a1047a):
#   tirx_kernels/ported/flashinfer/topk/stable_sort_topk_by_value.py L6-L36 (operator: re-sort each row's (value, index)
#   pairs by value, descending, in place; stable = equal values keep their incoming order), L586-L601
#   (assert_reference_is_stable_sort: "torch.sort(..., descending=True, stable=True) is the definition this kernel
#   implements"; values and indices gathered with that order, compared exactly), L604-L638 (run_test: exact compare).
#   Port of FlashInfer StableSortTopKByValueKernel (include/flashinfer/topk.cuh:3090-3168 @ f2e04400).
"""Per row r: order = torch.sort(out_val[r], descending=True, stable=True).indices;
new out_val[r] = out_val[r][order], new out_idx[r] = out_idx[r][order]   (in place: outputs overwrite the inputs).
Written with pairwise ranks: element i goes to position
    rank_i = #{j : v_j > v_i} + #{j < i : v_j == v_i}      (descending, ties keep the incoming position order)
and position p receives sum_i where(rank_i == p, x_i, 0). No sort op."""
import torch


def reference(out_val, out_idx):
    R, K = out_val.shape
    v = out_val.float()
    a = v.unsqueeze(-1)                                   # v_i [R, K, 1]
    b = v.unsqueeze(-2)                                   # v_j [R, 1, K]
    pos = torch.arange(K, device=v.device)
    earlier = pos.reshape(1, K) < pos.reshape(K, 1)       # [i, j]: j < i
    rank = ((b > a) | ((b == a) & earlier)).to(torch.int32).sum(dim=-1)                 # [R, K]
    hit = rank.unsqueeze(1) == pos.to(torch.int32).reshape(1, K, 1)                     # [R, p, i]
    new_val = torch.where(hit, out_val.unsqueeze(1), torch.zeros_like(out_val.unsqueeze(1))).sum(dim=-1)
    new_idx = torch.where(hit, out_idx.unsqueeze(1), torch.zeros_like(out_idx.unsqueeze(1))).sum(dim=-1)
    return new_val.to(out_val.dtype), new_idx.to(torch.int32)
