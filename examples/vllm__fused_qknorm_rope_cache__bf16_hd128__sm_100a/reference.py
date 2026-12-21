# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/fused_qknorm_rope_cache_kernel.cu
#         tests/kernels/test_fused_qknorm_rope_cache.py (norm_rope_reference + reshape_and_cache_flash for the caches)
"""vLLM fused_qknorm_rope_cache, bf16, head_dim 128, partial NeoX RoPE (rotary_dim 64), auto (bf16) caches.

q/k heads: y = bf16(x * rsqrt(mean(x^2) + eps) * (w + bias)); then for i < 32 (rotary_pairs):
  y[i] = y[i] * cos[p, i] - y[i + 32] * sin[p, i],  y[i + 32] = y[i] * sin[p, i] + y[i + 32] * cos[p, i]
(p = positions[t]); dims 64..127 keep the normalized value. v heads are copied unchanged.
k_out/v_out rows are also stored to k_cache/v_cache[slot // 16, slot % 16] (slot = slot_mapping[t]);
cache entries that no token names keep their contents.
"""
import torch


def _norm_rope(x, w, cos, sin, eps, bias):
    xf = x.float()
    y = (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * (w.float() + bias)).to(x.dtype).float()
    half = cos.shape[-1]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    y0, y1, rest = y[..., :half], y[..., half:2 * half], y[..., 2 * half:]
    return torch.cat([y0 * c - y1 * s, y0 * s + y1 * c, rest], dim=-1).to(x.dtype)


def _insert(cache, rows_value, slot):
    nb, bs, h, d = cache.shape
    flat = cache.reshape(nb * bs, h, d)
    index = torch.arange(nb * bs, device=cache.device)
    for t in range(slot.shape[0]):
        flat = torch.where((index == slot[t]).reshape(-1, 1, 1), rows_value[t].unsqueeze(0), flat)
    return flat.reshape(nb, bs, h, d)


def reference(qkv, q_weight, k_weight, cos, sin, positions, slot_mapping, k_cache, v_cache, epsilon, norm_weight_bias):
    hk = k_cache.shape[2]
    hq = qkv.shape[1] - 2 * hk
    cos_t = cos[positions].float()
    sin_t = sin[positions].float()
    q = _norm_rope(qkv[:, :hq], q_weight, cos_t, sin_t, epsilon, norm_weight_bias)
    k = _norm_rope(qkv[:, hq:hq + hk], k_weight, cos_t, sin_t, epsilon, norm_weight_bias)
    v = qkv[:, hq + hk:]
    return q, k, v, _insert(k_cache, k, slot_mapping), _insert(v_cache, v, slot_mapping)
