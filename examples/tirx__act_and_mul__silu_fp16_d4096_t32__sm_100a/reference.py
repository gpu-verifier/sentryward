# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/activation/act_and_mul.py
# (port of flashinfer act_and_mul_kernel<half, silu>, include/flashinfer/activation.cuh @ f2e04400; upstream test reference:
# torch.nn.functional.silu(x[..., :d]) * x[..., d:]).
"""out[t, i] = fp16(silu(x) * y) with x = input[t, i], y = input[t, d + i], computed in float."""
import torch


def reference(input_global):
    d = input_global.shape[-1] // 2
    x = input_global[..., :d].float()
    y = input_global[..., d:].float()
    return (x / (1.0 + torch.exp(-x)) * y).to(input_global.dtype)
