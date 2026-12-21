# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/vllm/models/muse_spark/common/layers.py (MulTanhSoftCap.forward)
"""out = soft_cap_temp * tanh(x * multiplier / soft_cap_temp), fp32; tanh(z) written as (exp(2z) - 1) / (exp(2z) + 1)."""
import torch


def reference(input, multiplier, soft_cap_temp):
    z = input.float() * multiplier / soft_cap_temp
    e = torch.exp(2.0 * z)
    return soft_cap_temp * ((e - 1.0) / (e + 1.0))
