# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tests/unittest/_torch/visual_gen/kernels/parallel_hw_agnostic/test_fused_dit_split_qk_norm_rope.py#L16-L49
"""TRT-LLM fused_dit_split_norm_rope (interleave=True): full-dim RMSNorm of [T, H*D] then interleaved RoPE with
per-token cos/sin [T, D] shared by all heads, in place, fp32 math. The test's rot (index assignment) is written with stack."""
import torch

H, D = 32, 128


def reference(q, weight, cos, sin, eps):
    T = q.shape[0]
    x = q.float()
    var = x.pow(2).mean(-1, keepdim=True)
    x = (x * torch.rsqrt(var + eps) * weight.float()).view(T, H, D)
    rot = torch.stack([-x[..., 1::2], x[..., 0::2]], dim=-1).reshape(T, H, D)
    out = x * cos.unsqueeze(1) + rot * sin.unsqueeze(1)
    return out.reshape(T, H * D).to(q.dtype)
