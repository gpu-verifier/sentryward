# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/cache_kernels_fused.cu
#         tests/kernels/core/test_rotary_embedding_mla_cache_fused.py (reference: RotaryEmbedding forward + concat_and_cache_mla)
"""MLA RoPE (NeoX, rot_dim 64) on q_pe and k_pe in place, then kv_cache[s // 64, s % 64] = [kv_c[t] | rope(k_pe[t])]
(s = slot_mapping[t]); cos = cache[p, :32], sin = cache[p, 32:], p = positions[t]. Other cache rows unchanged."""
import torch


def _rope(x, cos, sin):
    h = x.shape[-1] // 2
    a, b = x[..., :h].float(), x[..., h:].float()
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


def reference(positions, q_pe, k_pe, kv_c, cos_sin_cache, kv_cache, slot_mapping):
    cs = cos_sin_cache[positions].float()
    cos, sin = cs[:, :32], cs[:, 32:]
    q = _rope(q_pe, cos.unsqueeze(1), sin.unsqueeze(1))
    k = _rope(k_pe, cos, sin)
    entry = torch.cat([kv_c, k], dim=-1)
    nb, bs, w = kv_cache.shape
    flat = kv_cache.reshape(nb * bs, w)
    rows = torch.arange(nb * bs, device=kv_cache.device)
    for t in range(slot_mapping.shape[0]):
        flat = torch.where((rows == slot_mapping[t]).reshape(-1, 1), entry[t].unsqueeze(0), flat)
    return q, k, flat.reshape(nb, bs, w)
