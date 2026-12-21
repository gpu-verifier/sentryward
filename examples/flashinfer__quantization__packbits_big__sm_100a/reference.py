# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/quantization.cuh
"""flashinfer.quantization.packbits(x, bitorder='big') (numpy.packbits semantics):
y[i] = x[8i] << 7 | x[8i+1] << 6 | ... | x[8i+7].
x is the bool tensor's byte storage (0 or 1 per element). uint8 multiplication wraps, so this equals the low byte
of the kernel's 16-bit shifts for any byte value.
"""
import torch


def reference(x):
    b = x.reshape(-1, 8)
    y = b[:, 0] * 128
    for j in range(1, 8):
        y = y | (b[:, j] * (1 << (7 - j)))
    return y
