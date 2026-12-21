# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Repeat.cu
import torch


def reference(repeats, cumsum):
    # compute_cuda_kernel: result[j] = i for cumsum[i] - repeats[i] <= j < cumsum[i] (torch.repeat_interleave(repeats)),
    # output length 640 = cumsum[-1] in this scenario
    total = 640
    j = torch.arange(total, device=repeats.device).reshape(total, 1)
    i = torch.arange(repeats.shape[0], device=repeats.device, dtype=torch.int32).reshape(1, -1)
    end = cumsum.reshape(1, -1)
    start = end - repeats.to(torch.int64).reshape(1, -1)
    hit = torch.logical_and(j >= start, j < end)
    return torch.where(hit, i, 0).sum(dim=1).to(torch.int32)
