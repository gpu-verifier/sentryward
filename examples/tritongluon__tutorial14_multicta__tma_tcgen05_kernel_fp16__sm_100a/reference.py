# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/14-multicta.py
# test_tma_tcgen05: assert_close(out, torch.matmul(a, b)); f32 accumulation, one rounding.
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.float16)
