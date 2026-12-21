# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/gemm/fp16_bf16_gemm.py
# run_test (L849-L861): C_ref = torch.matmul(A, B.T), A [M, K], B [N, K] fp16; the kernel accumulates in f32 (TMEM)
# and rounds once to fp16.
import torch


def reference(a, b):
    return (a.float() @ b.float().T).to(torch.float16)
