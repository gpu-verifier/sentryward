# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tests/unittest/_torch/attention/kernels/parallel_hw_agnostic/test_fused_qk_norm_rope.py
# Kernel: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/fusedQKNormRopeKernel.cu#L157-L301
"""TRT-LLM fused_qk_norm_rope (in place, NeoX, full rotary dim): per Q and K head RMSNorm with the q/k weight (fp32 math),
then rotate_half RoPE with theta = pos * base^(-2i/rotary_dim), i = d mod 64; V heads unchanged. One bf16 rounding."""
import math

import torch

HQ, HK, HV, D = 32, 8, 8, 128


def _norm_rope(x, w, cos, sin, eps):
    var = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps) * w.float()
    half = D // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


def reference(qkv, q_weight, k_weight, position_ids, eps, base):
    T = qkv.shape[0]
    x = qkv.view(T, HQ + HK + HV, D)
    half = D // 2
    i = torch.arange(half, dtype=torch.float32, device=qkv.device)
    inv_freq = torch.exp2(i * (-2.0 * math.log2(base) / D))
    theta = position_ids.float().unsqueeze(1) * inv_freq.unsqueeze(0)          # [T, 64]
    cos = torch.cat([theta.cos(), theta.cos()], dim=-1).unsqueeze(1)
    sin = torch.cat([theta.sin(), theta.sin()], dim=-1).unsqueeze(1)
    q = _norm_rope(x[:, :HQ].float(), q_weight, cos, sin, eps).to(qkv.dtype)
    k = _norm_rope(x[:, HQ:HQ + HK].float(), k_weight, cos, sin, eps).to(qkv.dtype)
    return torch.cat([q, k, x[:, HQ + HK:]], dim=1).reshape(T, (HQ + HK + HV) * D)
