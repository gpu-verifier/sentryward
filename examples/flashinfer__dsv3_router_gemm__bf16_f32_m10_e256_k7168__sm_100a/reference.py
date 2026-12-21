# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/gemm/dsv3_router_gemm.cuh
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/model_optimizations/test_router_gemms.py
"""DeepSeek-V3 router GEMM: out[m, e] = sum_k mat_a[m, k] * mat_b[k, e], bf16 inputs, f32 accumulate and output.

mat_a [10, 7168]; mat_b [7168, 256] (column-major on the device, contiguous here); out [10, 256] f32.
"""
import torch


def reference(mat_a, mat_b):
    return mat_a.float() @ mat_b.float()
