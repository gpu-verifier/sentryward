# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/experimental/primitives/reduction/cluster_tmem_reduce.py
# expected(src, "32x32b", "add"): view[:, :, 0] = src[:, :32, 0]; return view.sum(dim=0) -> shape (32, 1).
import torch


def reference(src):
    return src[:, :32, 0:1].sum(dim=0)
