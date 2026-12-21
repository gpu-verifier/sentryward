# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/convolution/example_convolution.py (ref_program(stride=1, padding=1, dilation=1))
"""NHWC data, (KH, KW, C, F) kernel -> NHWC out = conv2d(data, kernel, stride 1, padding 1, dilation 1), f32 accumulation, f16 out."""
import torch


def reference(data, kernel):
    # conv2d written as one GEMM over the im2col matrix (column order kh, kw, c, the kernel's kernel_flat row order)
    # of the zero-padded NHWC input; same math as torch.conv2d(stride 1, padding 1, dilation 1)
    n, h, w, ch = data.shape
    x = data.float()
    zc = torch.zeros(n, h, 1, ch, dtype=torch.float32, device=data.device)
    x = torch.cat([zc, x, zc], dim=2)
    zr = torch.zeros(n, 1, w + 2, ch, dtype=torch.float32, device=data.device)
    x = torch.cat([zr, x, zr], dim=1)
    cols = torch.cat([x[:, kh:kh + h, kw:kw + w, :] for kh in range(3) for kw in range(3)], dim=-1)   # [n, h, w, 9c]
    out = cols @ kernel.float().reshape(9 * ch, kernel.shape[-1])
    return out.to(torch.float16)
