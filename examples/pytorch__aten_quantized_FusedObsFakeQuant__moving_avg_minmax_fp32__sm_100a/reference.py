# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/quantized/cuda/FusedObsFakeQuant.cu#L115-L145
# MovingAverageMinMax with observer_on == 1: running = isinf(running) ? curr : running + c * (curr - running)
# (torch.ao.quantization MovingAverageMinMaxObserver semantics). isinf written as |x| == inf.
import torch


def reference(x_min, x_max, running_min, running_max, averaging_const):
    inf = float("inf")
    new_min = torch.where(torch.abs(running_min) == inf, x_min, running_min + averaging_const * (x_min - running_min))
    new_max = torch.where(torch.abs(running_max) == inf, x_max, running_max + averaging_const * (x_max - running_max))
    return new_min, new_max
