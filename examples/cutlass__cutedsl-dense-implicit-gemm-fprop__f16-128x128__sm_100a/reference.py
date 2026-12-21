# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/conv/dense_implicit_gemm_fprop.py
# run(): output_ref = F.conv3d(input.permute(0,4,1,2,3), filter.permute(0,4,1,2,3), stride 1, padding 1, dilation 1) in f32,
# identity epilogue, narrowed once to f16; tensors are stored NDHWC (input/output) and KTRSC (filter).
# The same convolution is written as zero padding (cat with zeros) + gather of the 27 taps (an explicit
# im2col over (t, r, s, c)) and one f32 matmul with the filter reshaped to [K, T*R*S*C]. Same real-valued result.
import torch


def reference(X, W):
    n, d, h, w, c = X.shape
    k, t, r, s, _ = W.shape
    xp = X.float()
    for dim in (1, 2, 3):   # zero padding of 1 on D, H, W
        shp = list(xp.shape)
        shp[dim] = 1
        z = xp.new_zeros(shp)
        xp = torch.cat([z, xp, z], dim=dim)
    cols = torch.cat([xp[:, i:i + d, j:j + h, l:l + w, :] for i in range(t) for j in range(r) for l in range(s)], dim=-1)
    y = cols.reshape(n * d * h * w, t * r * s * c) @ W.float().reshape(k, t * r * s * c).T
    return y.reshape(n, d, h, w, k).to(torch.float16)
