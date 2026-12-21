# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/input_transform_gemm.py
# InputTransformSSGemmKernel with the identity transform used by run(): D = transform(A, B)[0] @ B^T (reference L1308:
# einsum "mkl,nkl->mnl" in f32); the accumulator is converted to the f16 output once. L = 1.
import torch


def reference(A, B):
    return (A.float() @ B.float().T).to(torch.float16)
