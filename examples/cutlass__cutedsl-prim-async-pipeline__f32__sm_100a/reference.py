# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/experimental/primitives/async_pipeline.py
# verify(): the pipeline copies src to dst through shared-memory stages; reference is the identity copy.
import torch


def reference(src):
    return src.clone()
