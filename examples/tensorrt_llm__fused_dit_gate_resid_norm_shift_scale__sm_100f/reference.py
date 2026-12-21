# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/fusedDiTGateResidNormShiftScaleKernel.cu
# (eager fallback: tensorrt_llm/_torch/visual_gen/models/ltx2/ltx2_core/utils_ltx2.py apply_fused_gate_resid_rmsnorm_shift_scale)
"""TRT-LLM fused DiT gate + residual + RMSNorm + shift/scale (bf16 output), in the kernel's rounding order.

mod = bf16(table) + ts (bf16 add) for gate / scale / shift; x_new = x + attn * gate in fp32, stored as bf16;
rms = rsqrt(sum(x_new_fp32^2) / D + eps); normed = bf16(bf16(x_new) * rms);
out = bf16(bf16(normed * bf16(1 + scale)) + shift).
"""
import torch

bf = torch.bfloat16


def reference(x, attn, gate_table, gate_ts, scale_table, scale_ts, shift_table, shift_ts, eps):
    gate = (gate_table.to(bf).float() + gate_ts.float()).to(bf)
    scale = (scale_table.to(bf).float() + scale_ts.float()).to(bf)
    shift = (shift_table.to(bf).float() + shift_ts.float()).to(bf)
    nf = x.float() + attn.float() * gate.float()
    x_new = nf.to(bf)
    rms = torch.rsqrt((nf * nf).sum(dim=-1, keepdim=True) / x.shape[-1] + eps)
    normed = (x_new.float() * rms).to(bf)
    one_p_s = (1.0 + scale.float()).to(bf)
    y = (normed.float() * one_p_s.float()).to(bf)
    out = (y.float() + shift.float()).to(bf)
    return x_new, out
