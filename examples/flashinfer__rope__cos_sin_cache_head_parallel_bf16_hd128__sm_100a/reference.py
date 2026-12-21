# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/pos_enc.cuh
"""FlashInfer apply_rope_with_cos_sin_cache, NeoX style, head-parallel kernel.

For token t with position p = pos_ids[t]: cos = cache[p, :64], sin = cache[p, 64:] (float), and for every q/k head
  out[:64] = x[:64] * cos - x[64:] * sin,   out[64:] = x[64:] * cos + x[:64] * sin,
computed in float and rounded once to bf16 (vec_apply_llama_rope_cos_sin). Test reference: RotaryEmbedding.forward_native.
"""
import torch


def rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def reference(q, k, cos_sin_cache, pos_ids):
    cache = cos_sin_cache[pos_ids]               # [T, 128]
    half = cache.shape[-1] // 2
    cos = cache[:, :half].unsqueeze(1)
    sin = cache[:, half:].unsqueeze(1)
    return rope(q, cos, sin), rope(k, cos, sin)
