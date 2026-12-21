# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ReflectionPad.cu
# reflection_pad2d (pad 2 on every side): out[..., y, x] = x[..., r(y), r(x)] where, for j = i - 2,
# r = -j if j < 0, 2 (n - 1) - j if j > n - 1, else j (reflection without repeating the edge).
# (Attempt 1 wrote r with integer abs, which the equivalence importer does not take; this is the same function.)
import torch


def _reflect(n, dev):
    j = torch.arange(n + 4, device=dev) - 2
    return torch.where(j < 0, -j, torch.where(j > n - 1, 2 * (n - 1) - j, j))


def reference(x):
    ry = _reflect(x.shape[2], x.device)
    rx = _reflect(x.shape[3], x.device)
    return x[:, :, ry.reshape(-1, 1), rx.reshape(1, -1)]
