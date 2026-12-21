# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/tools/util/include/cutlass/util/reference/host/convolution.h
"""CUTLASS 3.x SM100 2-D convolution (cross-correlation, pad 1, stride 1, dilation 1, 3x3 filter), alpha = 1, beta = 0.

NHWC activations, KRSC filter. Written with zero rows/columns concatenated and shifted slices; same sums as cutlass::reference::host::Conv2dFprop/Dgrad/Wgrad.
  fprop: y[n,p,q,k]  = sum_{r,s,c} x[n,p+r-1,q+s-1,c] * w[k,r,s,c]
  dgrad: dx[n,h,w,c] = sum_{k,r,s} dy[n,h+1-r,w+1-s,k] * w[k,r,s,c]
  wgrad: dw[k,r,s,c] = sum_{n,p,q} dy[n,p,q,k] * x[n,p+r-1,q+s-1,c]
"""
import torch


def _pad1(t):
    n, h, w, c = t.shape
    zr = torch.zeros(n, 1, w, c, dtype=t.dtype, device=t.device)
    t = torch.cat([zr, t, zr], dim=1)
    zc = torch.zeros(n, h + 2, 1, c, dtype=t.dtype, device=t.device)
    return torch.cat([zc, t, zc], dim=2)


def _patches(t, flip=False):
    n, h, w, c = t.shape
    tp = _pad1(t)
    views = [tp[:, (2 - r if flip else r):(2 - r if flip else r) + h, (2 - s if flip else s):(2 - s if flip else s) + w, :]
             for r in range(3) for s in range(3)]
    return torch.stack(views, dim=3).reshape(n * h * w, 9 * c)


def fprop(x, w):
    n, h, wd, _ = x.shape
    k = w.shape[0]
    return (_patches(x.float()) @ w.float().reshape(k, -1).T).reshape(n, h, wd, k)


def dgrad(dy, w):
    n, h, wd, k = dy.shape
    c = w.shape[3]
    w2 = w.float().permute(1, 2, 0, 3).reshape(9 * k, c)
    return (_patches(dy.float(), flip=True) @ w2).reshape(n, h, wd, c)


def wgrad(dy, x):
    n, h, wd, k = dy.shape
    c = x.shape[3]
    px = _patches(x.float()).reshape(n * h * wd, 9, c)
    d = dy.float().reshape(n * h * wd, k)
    return torch.stack([d.T @ px[:, i, :] for i in range(9)], dim=1).reshape(k, 3, 3, c)


def reference(dy, x):
    return wgrad(dy, x).to(torch.float16)
