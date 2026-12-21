# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/glu_gemm.py
# GatedLinearUnitGemmKernel, gate "swiglu": D = (A @ B0) * swiglu(A @ B1) (run() reference L527-L529). Epilogue (L375-L378):
# both f32 accumulators are converted to the output dtype f16; the gate is x / (1 + exp2(x * -1.4426950408889634)) of the f16
# value (GLU_GATE_ACTIVATIONS["swiglu"], in-kernel form), converted to f16; the product is f16.
import torch


def reference(A, B0, B1):
    x0 = (A.float() @ B0.float().T).to(torch.float16).float()
    x1 = (A.float() @ B1.float().T).to(torch.float16).float()
    gate = (x1 / (1 + torch.exp2(x1 * -1.4426950408889634))).to(torch.float16).float()
    return (x0 * gate).to(torch.float16)
