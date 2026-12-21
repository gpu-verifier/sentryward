# Source: pytorch/pytorch @ 43c65fea9019d7722a5cbb4ef70313279bba9af2
#  torch/_decomp/decompositions.py L5136-L5281 (_grid_sampler_2d, upstream's PyTorch definition of aten.grid_sampler_2d;
#  registered at L5314-L5330 with @pw_cast_for_opmath: computed in float32, result cast back to the input dtype).
#  Kernel: aten/src/ATen/native/cuda/GridSampler.cu L24-L116 (grid_sampler_2d_kernel, opmath float), helpers
#  GridSampler.cuh L25-L33 (unnormalize), L150-L185 (compute_coordinates / source index).
# out[n, c, h, w] = sum over the 4 bilinear corners (in-bounds only) of x[n, c, iy, ix] * weight (bilinear), or the
# nearest in-bounds pixel (round half to even) else 0 (nearest). Padding zeros / border; reflection is not needed by
# this input and is not written.
import torch


def reference(x, grid, interpolation_mode, padding_mode, align_corners):
    N, C, iH, iW = x.shape
    _, oH, oW, _ = grid.shape
    a = x.float()
    g = grid.float()
    assert interpolation_mode in (0, 1) and padding_mode in (0, 1)

    def source_index(coords, size):
        mul = (size * 0.5 - 0.5) if align_corners else (size * 0.5)
        c = coords * mul + (size * 0.5 - 0.5)
        if padding_mode == 1:
            c = torch.clamp(c, 0, size - 1)
        return c

    n_idx = torch.arange(N, device=x.device).view(N, 1, 1, 1)
    c_idx = torch.arange(C, device=x.device).view(1, C, 1, 1)

    def summand(ix, iy, w):
        cond = (ix >= 0) & (ix < iW) & (iy >= 0) & (iy < iH)                  # [N, oH, oW]
        xi = torch.where(cond, ix, 0).to(torch.int64).view(N, 1, oH, oW)
        yi = torch.where(cond, iy, 0).to(torch.int64).view(N, 1, oH, oW)
        wc = torch.where(cond, w, 0.0).view(N, 1, oH, oW)
        return a[n_idx, c_idx, yi, xi] * wc

    ix = source_index(g[..., 0], iW)
    iy = source_index(g[..., 1], iH)
    if interpolation_mode == 0:
        ix_nw, iy_nw = ix.floor(), iy.floor()
        ix_ne, iy_ne = ix_nw + 1, iy_nw
        ix_sw, iy_sw = ix_nw, iy_nw + 1
        ix_se, iy_se = ix_ne, iy_sw
        out = (summand(ix_nw, iy_nw, (ix_se - ix) * (iy_se - iy))
               + summand(ix_ne, iy_ne, (ix - ix_sw) * (iy_sw - iy))
               + summand(ix_sw, iy_sw, (ix_ne - ix) * (iy - iy_ne))
               + summand(ix_se, iy_se, (ix - ix_nw) * (iy - iy_nw)))
    else:
        out = summand(ix.round(), iy.round(), torch.ones_like(ix))
    return out.to(x.dtype)
