# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/norm/fused_dit_layernorm.py
# (_math_oracle, mode rss; port of flashinfer meta_fused_layernorm, include/flashinfer/norm/fused_dit_layernorm.cuh @ f2e04400).
"""Residual add + LayerNorm (no affine) + DiT scale/shift modulation, bf16 outputs.

r = float(residual) + float(input); residual_output = bf16(r)
mean = mean(r); var = max(mean(r^2) - mean^2, 0); n = (r - mean) * rsqrt(var + eps)
norm_output = bf16(n * (1 + (scale + scale_bias)) + (shift + shift_bias))
"""
import torch


def reference(input_buffer, residual_buffer, scale_buffer, scale_bias_buffer, shift_buffer, shift_bias_buffer, eps):
    r = residual_buffer.float() + input_buffer.float()
    mean = r.mean(dim=-1, keepdim=True)
    mean_sq = (r * r).mean(dim=-1, keepdim=True)
    var = torch.clamp_min(mean_sq - mean * mean, 0.0)
    n = (r - mean) * torch.rsqrt(var + eps)
    scale = scale_buffer.float() + scale_bias_buffer.float()
    shift = shift_buffer.float() + shift_bias_buffer.float()
    out = n * (1.0 + scale) + shift
    return r.to(torch.bfloat16), out.to(torch.bfloat16)
