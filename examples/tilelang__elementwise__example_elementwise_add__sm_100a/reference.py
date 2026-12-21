# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/elementwise/example_elementwise_add.py (ref_program: x + y)
import torch


def reference(A, B):
    return A + B
