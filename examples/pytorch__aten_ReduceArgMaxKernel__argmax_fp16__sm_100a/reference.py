# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ReduceArgMaxKernel.cu
import torch


def reference(x):
    # ArgMaxOps<float> (SharedReduceOps.h): index of the maximum along dim 1; ties keep the lower index
    # (torch.argmax semantics). Written with amax/where/amin.
    m = x.float().amax(dim=1, keepdim=True)
    idx = torch.arange(x.shape[1], device=x.device, dtype=torch.int64).reshape(1, -1)
    big = idx * 0 + x.shape[1]          # constant N (index past the end) for non-maximal positions
    return torch.where(x.float() == m, idx, big).amin(dim=1)
