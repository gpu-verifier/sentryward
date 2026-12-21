# Source: https://github.com/NVIDIA/cudnn-frontend/blob/7b5327b32907b9dd21d85a393d62f9573d7f0116/python/cudnn/gemm/cutedsl/dense/swiglu/dense_gemm_persistent_swiglu.py
# (epilogue L1036-L1060), ported as https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/cudnn/swiglu/dense_gemm_persistent_swiglu.py
# acc = alpha * (A @ B^T) in f32; AB12 = acc rounded to bf16. The epilogue walks 32-column subtiles in pairs
# (subtile 2j = x, 2j+1 = gate): C[:, 32j + i] = x * gate * rcp(1 + exp2(-gate * log2(e))), rounded to bf16.
import torch

LOG2_E = 1.4426950408889634


def reference(a, b, alpha):
    acc = (a.float() @ b.float().T) * alpha
    M, N = acc.shape
    blocks = acc.reshape(M, N // 64, 2, 32)
    x, g = blocks[:, :, 0, :], blocks[:, :, 1, :]
    rcp = 1.0 / (1.0 + torch.exp2(g * -LOG2_E))
    c = ((x * g) * rcp).reshape(M, N // 2)
    return acc.to(torch.bfloat16), c.to(torch.bfloat16)
