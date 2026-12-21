# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/transformers/cuda/attention.cu#L198-L300
# q = (qkv_q + bias_q) * inv_sqrt_dim_per_head, k = qkv_k + bias_k, v = qkv_v + bias_v (float accumulation, fp16 result),
# each reshaped [B, T, NH, DH] -> [B, NH, T, DH]; output stacked as [3, B, NH, T, DH].
import torch

NH = 8


def reference(qkv, qkv_bias, inv_sqrt_dim_per_head):
    b, t, d3 = qkv.shape
    d = d3 // 3
    dh = d // NH
    x = qkv.float() + qkv_bias.float()
    q = x[:, :, :d] * inv_sqrt_dim_per_head
    k = x[:, :, d:2 * d]
    v = x[:, :, 2 * d:]
    parts = [p.half().reshape(b, t, NH, dh).permute(0, 2, 1, 3) for p in (q, k, v)]
    return torch.stack(parts, dim=0)
