# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/EmbeddingBag.cu
# embedding_bag 'sum' (no per-sample weights, no padding index): bag b covers e in [begin_b, end_b) with begin_0 = 0,
# begin_b = offsets[b], end_b = offsets[b + 1] (numIndices for the last bag); out[b, f] = sum of weight[idx[e], f] in float,
# stored fp16; offset2bag[e] = b of the bag containing e; bag_size[b] = end_b - begin_b. Written as masked sums.
import torch


def reference(idx, offsets, weight):
    ni, nb = idx.shape[0], offsets.shape[0]
    e = torch.arange(ni, device=idx.device).view(1, ni)
    b = torch.arange(nb, device=idx.device).view(nb, 1)
    begin = torch.where(b == 0, 0, offsets.view(nb, 1))
    end = torch.cat([offsets[1:], torch.zeros(1, dtype=offsets.dtype, device=offsets.device) + ni]).view(nb, 1)
    m = (e >= begin) & (e < end)
    rows = weight.index_select(0, idx).float()
    out = torch.where(m.unsqueeze(-1), rows.unsqueeze(0), 0.0).sum(dim=1).to(weight.dtype)
    offset2bag = torch.where(m, b, 0).sum(dim=0)
    bag_size = torch.where(m, 1, 0).sum(dim=1)
    return out, offset2bag, bag_size
