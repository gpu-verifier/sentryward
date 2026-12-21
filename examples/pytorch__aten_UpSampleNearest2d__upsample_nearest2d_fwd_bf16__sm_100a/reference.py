# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/UpSample.cuh
# upsample_nearest2d ('nearest', scale 2): src = min(floor(dst * 0.5), in - 1) = dst // 2.
import torch


def reference(x):
    h, w = x.shape[2], x.shape[3]
    sy = (torch.arange(2 * h, device=x.device) // 2).clamp(max=h - 1)
    sx = (torch.arange(2 * w, device=x.device) // 2).clamp(max=w - 1)
    return x[:, :, sy.reshape(-1, 1), sx.reshape(1, -1)]
