# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/ForeachFunctors.cuh
# _foreach_add(xs, ys, alpha): out_i = bf16(float(x_i) + alpha * float(y_i)), alpha = 0.5 (opmath float).
import torch


def reference(x0, x1, x2, x3, y0, y1, y2, y3):
    return tuple((x.float() + 0.5 * y.float()).to(x.dtype) for x, y in ((x0, y0), (x1, y1), (x2, y2), (x3, y3)))
