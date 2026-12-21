# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/SegmentReduce.cu
# segment_reduce 'sum' along axis 0: out[s, :] = sum of data[j, :] for offsets[s] <= j < offsets[s + 1] (float accumulation,
# initial value 0), stored fp16. Written as a masked sum over all 64 rows.
import torch


def reference(data, offsets):
    n = data.shape[0]
    j = torch.arange(n, device=data.device).view(1, n)
    m = (j >= offsets[:-1].view(-1, 1)) & (j < offsets[1:].view(-1, 1))
    return torch.where(m.unsqueeze(-1), data.float().unsqueeze(0), 0.0).sum(dim=1).to(data.dtype)
