# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/im2col.cuh
# im2col (unfold) with a 3 x 3 kernel, padding 1, stride 1: col[c * 9 + i * 3 + j, h * W + w] = x[c, h - 1 + i, w - 1 + j],
# 0 outside the image.
import torch


def reference(x):
    c, h, w = x.shape
    hh, ww = torch.arange(h, device=x.device), torch.arange(w, device=x.device)
    taps = []
    for i in range(3):
        for j in range(3):
            ih, iw = hh - 1 + i, ww - 1 + j
            m = ((ih >= 0) & (ih < h)).reshape(-1, 1) & ((iw >= 0) & (iw < w)).reshape(1, -1)
            v = x[:, ih.clamp(min=0, max=h - 1).reshape(-1, 1), iw.clamp(min=0, max=w - 1).reshape(1, -1)]
            taps.append(torch.where(m, v, torch.zeros_like(v)))
    return torch.stack(taps, dim=1).reshape(c * 9, h * w)
