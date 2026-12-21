"""Mathematical reference; source: https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/launch.cu (reference_gemm<bf16, bf16, transpose_b=false>, see
https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/common.cuh) for https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/level_09.cu: D[m, n] = sum_k A[m, k] * B[k, n], bf16."""
import torch


def reference(A, B):
    return (A.float() @ B.float()).to(torch.bfloat16)
