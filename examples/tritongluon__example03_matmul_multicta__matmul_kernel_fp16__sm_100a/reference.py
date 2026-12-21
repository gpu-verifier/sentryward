# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/examples/gluon/03-matmul-multicta.py
# upstream test: assert_close(c, torch.matmul(a, b)); f32 accumulation, one rounding.
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.float16)
