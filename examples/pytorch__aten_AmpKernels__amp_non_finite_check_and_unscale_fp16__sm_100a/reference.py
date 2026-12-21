# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/AmpKernels.cu
# _amp_foreach_non_finite_check_and_unscale_: each grad element becomes half(inv_scale == 1 ? val : val * inv_scale) in float
# (both arms equal val * inv_scale); found_inf (set to 1 on a non-finite value) is not compared.
import torch


def reference(g0, g1, g2, g3, inv_scale):
    s = inv_scale[0]
    return tuple((g.float() * s).to(g.dtype) for g in (g0, g1, g2, g3))
