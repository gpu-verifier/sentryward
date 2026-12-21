# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/DepthwiseConv2d.cu
# Depthwise conv2d weight gradient (3 x 3, stride 1, padding 1): grad_w[c, 0, kh, kw] = sum over (n, h, w) with the input tap
# (h - 1 + kh, w - 1 + kw) inside the image of x[n, c, h - 1 + kh, w - 1 + kw] * grad_out[n, c, h, w]: one flat sum over the
# valid (n, h, w) terms of each tap, written in the kernel's grouping: per lane over h, then over w (lanes), then over n (warps).
# (Attempt 1: all N * H * W terms with zeros for out-of-image taps; attempt 2: one flat sum over the valid terms; same value.)
import torch


def reference(grad_out, x):
    b, c, h, w = x.shape
    taps = []
    for kh in range(3):
        for kw in range(3):
            h0, h1 = max(0, 1 - kh), min(h, h + 1 - kh)
            w0, w1 = max(0, 1 - kw), min(w, w + 1 - kw)
            v = x[:, :, h0 + kh - 1:h1 + kh - 1, w0 + kw - 1:w1 + kw - 1] * grad_out[:, :, h0:h1, w0:w1]
            taps.append(v.sum(dim=2).sum(dim=2).sum(dim=0))   # over h (per lane), then w (warp lanes), then n (warps)
    return torch.stack(taps, dim=1).reshape(c, 1, 3, 3)
