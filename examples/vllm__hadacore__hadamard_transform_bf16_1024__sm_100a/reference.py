# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu
# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/tests/kernels/quantization/test_hadacore.py
"""vLLM hadacore_transform, had_size 1024: y = x @ H.T / sqrt(1024), H the Sylvester Hadamard matrix
(compressed_tensors deterministic_hadamard_matrix, H[i, j] = (-1)^popcount(i & j)).
Computed as the fast Walsh-Hadamard butterfly over the 10 index bits (same matrix), fp32, cast to bf16.
"""
import torch


def reference(x):
    rows, n = x.shape
    bits = n.bit_length() - 1
    y = x.float().reshape([rows] + [2] * bits)
    for axis in range(1, bits + 1):
        a = y.select(axis, 0)
        b = y.select(axis, 1)
        y = torch.stack([a + b, a - b], dim=axis)
    return (y.reshape(rows, n) / (2.0 ** (bits / 2))).to(torch.bfloat16)
