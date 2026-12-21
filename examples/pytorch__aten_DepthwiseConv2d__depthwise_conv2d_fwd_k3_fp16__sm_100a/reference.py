# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/DepthwiseConv2d.cu
# Depthwise conv2d (groups = channels, 3 x 3, stride 1, padding 1, bias): out[n, c, h, w] = bias[c] + sum over the 9 taps of
# w[c, 0, kh, kw] * x[n, c, h - 1 + kh, w - 1 + kw] (taps outside the image are 0), float accumulation, fp16 store.
# The 9 taps are one flat reduction axis.
import torch


def reference(x, weight, bias):
    b, c, h, w = x.shape
    xf, wf = x.float(), weight.float()
    hh, ww = torch.arange(h, device=x.device), torch.arange(w, device=x.device)
    taps = []
    for kh in range(3):
        for kw in range(3):
            ih, iw = hh - 1 + kh, ww - 1 + kw
            m = ((ih >= 0) & (ih < h)).reshape(-1, 1) & ((iw >= 0) & (iw < w)).reshape(1, -1)
            v = xf[:, :, ih.clamp(min=0, max=h - 1).reshape(-1, 1), iw.clamp(min=0, max=w - 1).reshape(1, -1)]
            t = wf[:, 0, kh, kw].reshape(1, c, 1, 1) * v
            taps.append(torch.where(m, t, torch.zeros_like(t)))
    s = torch.stack(taps, dim=-1).sum(dim=-1)
    return (bias.float().reshape(1, c, 1, 1) + s).to(x.dtype)
