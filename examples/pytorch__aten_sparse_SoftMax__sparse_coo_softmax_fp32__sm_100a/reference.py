# Source: pytorch/pytorch @ 43c65fea9019d7722a5cbb4ef70313279bba9af2
#  Upstream reference: test/test_sparse.py L3857-L3917 (sparse_softmax: pool of each nnz entry = its indices with the
#  softmax dim zeroed; mx[p] = max of the pool's values; out[n] = exp(v[n] - mx[p(n)]) / sum over the pool).
#  Pool structure as upstream builds it for the kernel: aten/src/ATen/native/sparse/cuda/SoftMax.cu L273-L374
#  (compute_pool_max: sorted_indices = nnz positions sorted by pool key, pool_sizes = run lengths, pool_offsets =
#  exclusive scan of pool_sizes, so pool p holds sorted_indices[pool_offsets[p] + j], j < pool_sizes[p]); kernel
#  L80-L136 (cuda_sparse_coo_softmax_kernel<float, false>).
# Softmax spelled with amax / exp / sum / div. The kernel's mx_rows input (the pool max, L333-L367) is not an argument:
# exp(v - m) / sum exp(v - m) does not depend on the shift m; the reference uses its own pool max.
# The scatter out[sorted_indices[off_p + j]] = ... is written as a gather: out[i] = sum over (p, j) of the pool
# entry's softmax value where that entry is i (each nnz position lies in exactly one pool under upstream's
# construction).
import torch


def reference(values, sorted_indices, pool_offsets, pool_sizes):
    nnz, nv = values.shape
    P = pool_offsets.shape[0]
    J = 32                                                        # max pool size (input: pool_sizes <= 32)
    j = torch.arange(J, device=values.device).view(1, J)
    pos = torch.clamp(pool_offsets.view(P, 1) + j, 0, nnz - 1)    # [P, J] positions in sorted_indices
    live = j < pool_sizes.view(P, 1)                              # [P, J]
    member = sorted_indices[pos]                                  # [P, J] nnz index of pool entry j
    v = values[member]                                            # [P, J, nv]
    neg = torch.zeros_like(v) - float("inf")
    mx = torch.where(live.unsqueeze(2), v, neg).amax(dim=1, keepdim=True)          # [P, 1, nv]
    e = torch.where(live.unsqueeze(2), torch.exp(v - mx), 0.0)                     # [P, J, nv]
    sm = e / e.sum(dim=1, keepdim=True)                                            # [P, J, nv]
    i = torch.arange(nnz, device=values.device).view(nnz, 1, 1)
    hit = live.unsqueeze(0) & (member.unsqueeze(0) == i)                           # [nnz, P, J]
    out = torch.where(hit.unsqueeze(3), sm.unsqueeze(0), 0.0).sum(dim=(1, 2))      # [nnz, nv]
    return out
