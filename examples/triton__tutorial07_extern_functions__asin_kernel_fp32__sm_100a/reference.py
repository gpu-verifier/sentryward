# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/07-extern-functions.py
"""Triton tutorial 07 asin_kernel: y = asin(x) through libdevice. Tutorial check: torch.asin(x)."""
import torch


def reference(x):
    return torch.asin(x)
