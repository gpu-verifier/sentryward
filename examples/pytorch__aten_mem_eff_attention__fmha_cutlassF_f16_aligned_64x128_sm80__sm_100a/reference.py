# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h
# Memory-efficient attention forward (no mask, no dropout): for each batch b and head h,
# out[b, :, h, :] = softmax(scale * q[b, :, h, :] @ k[b, :, h, :]^T) @ v[b, :, h, :] (fp32 accumulation, fp16 result), BMHK layout.
import torch


def reference(query, key, value, scale):
    q = query.float().permute(0, 2, 1, 3)
    k = key.float().permute(0, 2, 1, 3)
    v = value.float().permute(0, 2, 1, 3)
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    p = torch.exp(s - torch.amax(s, dim=-1, keepdim=True))
    o = torch.matmul(p, v) / torch.sum(p, dim=-1, keepdim=True)
    return o.permute(0, 2, 1, 3).half()
