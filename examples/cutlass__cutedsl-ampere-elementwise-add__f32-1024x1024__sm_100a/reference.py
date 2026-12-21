# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/ampere/kernel/elementwise/elementwise_add.py
# run_elementwise_add: torch.testing.assert_close(a + b, c)
import torch


def reference(A, B):
    return A + B
