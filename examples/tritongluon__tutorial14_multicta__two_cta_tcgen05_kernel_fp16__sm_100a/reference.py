# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/14-multicta.py
# test_two_cta_tcgen05: assert_close(c, torch.matmul(a, b)).
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.float16)
