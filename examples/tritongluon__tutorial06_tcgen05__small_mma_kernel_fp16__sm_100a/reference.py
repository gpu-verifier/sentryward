# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/06-tcgen05.py
# test_small_mma: torch.testing.assert_close(A @ B + C, D); the kernel loads C into TMEM and runs tcgen05_mma(A, B, acc) with
# f32 accumulation, then stores D (fp32).
import torch


def reference(A, B, C):
    return A.float() @ B.float() + C
