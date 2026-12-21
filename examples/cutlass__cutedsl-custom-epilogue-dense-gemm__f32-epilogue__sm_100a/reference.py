# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/efc/custom_epilogue_dense_gemm.py
# epilogue(efc_config, C, D, alpha, beta, X, x_factor, Y) (L450-L459): Y.store(acc); D.store(relu(acc*alpha + C*beta) + X*x_factor).
# acc = einsum("mkl,nkl->mnl", A, B) in f32 (common_dense_gemm_efc.py evaluate_on_cpu, L1954). L = 1. Outputs (D, Y).
import torch


def reference(A, B, C, X, alpha, beta, x_factor):
    acc = A.float() @ B.float().T
    # relu as maximum(x, 0)
    pre = acc * alpha + C.float() * beta
    D = torch.maximum(pre, torch.zeros_like(pre)) + X.float() * x_factor
    return D, acc
