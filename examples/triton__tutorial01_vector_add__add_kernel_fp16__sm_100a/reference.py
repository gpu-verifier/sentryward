# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/01-vector-add.py
"""Triton tutorial 01 add_kernel: output = x + y (fp16). Tutorial check: torch x + y."""


def reference(x, y):
    return x + y
