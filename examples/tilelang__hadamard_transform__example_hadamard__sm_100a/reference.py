# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/hadamard_transform/example_hadamard.py (ref_program: unnormalized fast Walsh-Hadamard transform)
import torch


def reference(A):
    dim = A.shape[-1]
    result = A
    half = 1
    while half < dim:
        pairs = result.reshape(A.shape[0], -1, 2, half)
        left = pairs[:, :, 0, :]
        right = pairs[:, :, 1, :]
        result = torch.cat((left + right, left - right), dim=-1)
        half *= 2
    return result.reshape(A.shape)
