# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/09-tma-gather-scatter.py
# async_gather_kernel / test_async_gather: out[i, :] = input[x_offsets[i], y_offset : y_offset + BLOCK_Y] (y_offset 0,
# BLOCK_Y 128); rows are declared in range, so no zero fill applies.
import torch


def reference(input, x_offsets):
    return input[x_offsets.long(), 0:128]
