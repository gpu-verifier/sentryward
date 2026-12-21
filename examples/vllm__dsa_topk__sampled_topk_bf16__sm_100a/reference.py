# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/attention/dsa/topk/sampled_topk.cuh
# (DSA sparse-indexer top-k; upstream semantics = torch.topk(logits[r, :length], 512).indices as a set)
"""vLLM DSA sampled top-k (K = 512): per row r, the indices of the 512 largest logits among columns [0, lengths[r]).
The kernel writes the index set in an order decided by shared-memory atomics, so upstream defines only the set; this reference
lists it in one fixed order: position p holds the column of rank p (descending value, ties to the lower column).
rank_i = #{j < len : x_j > x_i or (x_j == x_i and j < i)}; out[r, p] = sum_i i * [i < len and rank_i == p]."""
import torch


def reference(logits, lengths):
    x = logits.float()
    rows, cols = x.shape
    k = 512
    col = torch.arange(cols, device=x.device)
    valid = col[None, :] < lengths[:, None]
    xi, xj = x[:, :, None], x[:, None, :]
    before = (xj > xi) | ((xj == xi) & (col[None, None, :] < col[None, :, None]))
    rank = (before & valid[:, None, :]).to(torch.int32).sum(dim=-1)
    p = torch.arange(k, device=x.device)
    hit = valid[:, None, :] & (rank[:, None, :] == p[None, :, None])
    return torch.where(hit, col[None, None, :], 0).sum(dim=-1).to(torch.int32)
