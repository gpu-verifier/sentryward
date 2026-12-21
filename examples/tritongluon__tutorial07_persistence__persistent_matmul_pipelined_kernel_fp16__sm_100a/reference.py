# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/07-persistence.py
# test_persistent_matmul_pipelined: torch.testing.assert_close(A @ B, C); fp16 inputs, f32 TMEM accumulation, one rounding.
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.float16)
