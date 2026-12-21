# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/dynamic_shape/example_dynamic.py (matmul_dynamic_mnk, trans_A = trans_B = False; ref A @ B)
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.float16)
