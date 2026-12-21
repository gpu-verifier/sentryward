# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/UpSampleBilinear2d.cu
# upsample_bilinear2d (align_corners False, scale 2): src = max(0.5 * (dst + 0.5) - 0.5, 0) (area_pixel_compute_source_index),
# i0 = trunc(src), i1 = i0 + (i0 < in - 1), lambda1 = src - i0, lambda0 = 1 - lambda1; float accumulation, fp16 store:
# out = l0h * (l0w * x[i0, j0] + l1w * x[i0, j1]) + l1h * (l0w * x[i1, j0] + l1w * x[i1, j1]).
import torch


def _axis(n_in, dev):
    d = torch.arange(2 * n_in, device=dev).float()
    src = (0.5 * (d + 0.5) - 0.5).clamp(min=0.0)
    i0 = src.to(torch.int64)
    i1 = torch.where(i0 < n_in - 1, i0 + 1, i0)
    l1 = src - i0.float()
    return i0, i1, 1.0 - l1, l1


def reference(x):
    h0, h1, a0, a1 = _axis(x.shape[2], x.device)
    w0, w1, b0, b1 = _axis(x.shape[3], x.device)
    xf = x.float()
    def g(hi, wi):
        return xf[:, :, hi.reshape(-1, 1), wi.reshape(1, -1)]
    a0, a1, b0, b1 = a0.reshape(-1, 1), a1.reshape(-1, 1), b0.reshape(1, -1), b1.reshape(1, -1)
    val = a0 * (b0 * g(h0, w0) + b1 * g(h0, w1)) + a1 * (b0 * g(h1, w0) + b1 * g(h1, w1))
    return val.to(x.dtype)
