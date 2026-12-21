# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/14-multicta.py
# test_multicta_softmax_f32: ref = torch.softmax(x, dim=1); kernel: y = exp(x - rowmax), z = y * (1 / rowsum).
import torch


def reference(x):
    m = x.amax(dim=1, keepdim=True)
    y = torch.exp(x - m)
    return y * (1.0 / y.sum(dim=1, keepdim=True))
