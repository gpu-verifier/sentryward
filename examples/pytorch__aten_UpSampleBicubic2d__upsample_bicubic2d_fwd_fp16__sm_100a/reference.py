# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/UpSample.cuh
# upsample_bicubic2d (align_corners False, scale 2, A = -0.75): real = 0.5 * (dst + 0.5) - 0.5 (no clamp for cubic),
# i = floor(real), t = real - i; coefficients [cc2(t + 1), cc1(t), cc1(1 - t), cc2(2 - t)] with
# cc1(x) = ((A + 2) x - (A + 3)) x x + 1 and cc2(x) = ((A x - 5 A) x + 8 A) x - 4 A; reads clamp the index to [0, n - 1];
# interpolate along x for the 4 rows i_y - 1 .. i_y + 2, then along y, in float; fp16 store.
# floor(real) is computed as trunc(real + 1) - 1, exact here because real >= -0.25.
import torch

A = -0.75


def _cc1(x):
    return ((A + 2) * x - (A + 3)) * x * x + 1


def _cc2(x):
    return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A


def _axis(n_in, dev):
    d = torch.arange(2 * n_in, device=dev).float()
    real = 0.5 * (d + 0.5) - 0.5
    i = (real + 1.0).to(torch.int64) - 1
    t = real - i.float()
    coeffs = [_cc2(t + 1.0), _cc1(t), _cc1(1.0 - t), _cc2((1.0 - t) + 1.0)]
    idx = [(i - 1 + k).clamp(min=0, max=n_in - 1) for k in range(4)]
    return idx, coeffs


def reference(x):
    yi, yc = _axis(x.shape[2], x.device)
    xi, xc = _axis(x.shape[3], x.device)
    xf = x.float()
    rows = []
    for k in range(4):
        v = [xf[:, :, yi[k].reshape(-1, 1), xi[j].reshape(1, -1)] for j in range(4)]
        cx = [c.reshape(1, -1) for c in xc]
        rows.append(v[0] * cx[0] + v[1] * cx[1] + v[2] * cx[2] + v[3] * cx[3])
    cy = [c.reshape(-1, 1) for c in yc]
    out = rows[0] * cy[0] + rows[1] * cy[1] + rows[2] * cy[2] + rows[3] * cy[3]
    return out.to(x.dtype)
