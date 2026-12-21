# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/EmbeddingBackwardKernel.cu
# sum_and_scatter: for each segment s < num_of_segments, the partial sums p in [pso[s], pso[s + 1]) (num_of_partial_segments for
# the last segment) are added in float and stored (bf16) into row sorted_indices[segment_offsets[s]] of grad_weight; other
# rows keep their contents (the zeros of the op). Pull form: segment rows are distinct (unique_by_key).
import torch


def reference(sorted_indices, grad_weight, segment_offsets, num_of_segments, grad_weight_per_segment,
              partials_per_segment_offset, num_of_partial_segments):
    nw, f = grad_weight.shape
    ns_max = partials_per_segment_offset.shape[0]
    mps = grad_weight_per_segment.shape[0]
    s = torch.arange(ns_max, device=grad_weight.device)
    valid = s < num_of_segments
    begin = partials_per_segment_offset
    nxt = torch.cat([partials_per_segment_offset[1:], partials_per_segment_offset[:1]])
    end = torch.where(s == num_of_segments - 1, num_of_partial_segments, nxt)
    p = torch.arange(mps, device=grad_weight.device).view(1, mps)
    m = (p >= begin.view(-1, 1)) & (p < end.view(-1, 1))
    segsum = torch.where(m.unsqueeze(-1), grad_weight_per_segment.unsqueeze(0), 0.0).sum(dim=1)
    target = torch.index_select(sorted_indices, 0, segment_offsets[:ns_max])
    r = torch.arange(nw, device=grad_weight.device).view(nw, 1)
    match = (target.view(1, -1) == r) & valid.view(1, -1)
    val = torch.where(match.unsqueeze(-1), segsum.unsqueeze(0), 0.0).sum(dim=1)
    hit = torch.where(match, 1, 0).sum(dim=1) > 0
    return torch.where(hit.unsqueeze(-1), val.to(grad_weight.dtype), grad_weight)
