# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/experimental/primitives/tma/tma_pipeline_warpspec.py
# verify(): TMA loads src tiles into swizzled smem, the consumer un-swizzles and stores to dst; dst == src exactly.
import torch


def reference(src):
    return src.clone()
