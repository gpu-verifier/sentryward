# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/vllm/models/kimi_k3/nvidia/ops/attn_res.py (_attn_res_kernel, the Triton reference path)
# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/kimi_k3/attn_res_kernel.cu
"""Kimi K3 AttnRes with num_blocks 0 (one source), delta and output RMSNorm (no block write).

updated_prefix = bf16(prefix + delta) (written back to prefix); with one source the AttnRes softmax is exactly one, so
mixed = updated_prefix; output = bf16(mixed * rsqrt(mean(mixed^2) + output_norm_eps) * output_norm_weight).
"""
import torch


def reference(prefix, delta, output_norm_weight, output_norm_eps):
    updated = (prefix.float() + delta.float()).to(torch.bfloat16)
    mixed = updated.float()
    rstd = torch.rsqrt((mixed * mixed).mean(dim=-1, keepdim=True) + output_norm_eps)
    output = (mixed * rstd * output_norm_weight.float().reshape(1, -1)).to(torch.bfloat16)
    return updated, output
