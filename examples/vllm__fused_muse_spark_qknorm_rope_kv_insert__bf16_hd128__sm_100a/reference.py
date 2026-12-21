# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/fused_muse_spark_qknorm_rope_kv_insert_kernel.cuh
#         tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py
"""Muse Spark fused Q/K RMSNorm (no weight) + GPT-J RoPE (rotary_dim = 128) in place in qkv, then K/V paged insert.
For q and k heads: y = x * rsqrt(mean(x^2) + eps); pairs (2i, 2i+1) rotate with cos = cs[p, i], sin = cs[p, 64 + i]; bf16.
v heads are unchanged. kv_cache[s // 16, h, s % 16] = [k_h | v_h] (s = slot_mapping[t]); other cache rows unchanged."""
import torch


def reference(qkv, cos_sin_cache, positions, slot_mapping, kv_cache, eps):
    t, slots, d = qkv.shape
    nb, nkv, bs, _ = kv_cache.shape
    nq = slots - 2 * nkv
    cs = cos_sin_cache[positions].float()                         # [T, 128]
    cos, sin = cs[:, :d // 2].unsqueeze(1), cs[:, d // 2:].unsqueeze(1)
    x = qkv[:, :nq + nkv].float()
    y = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    e, o = y[..., 0::2], y[..., 1::2]
    qk = torch.stack((e * cos - o * sin, e * sin + o * cos), dim=-1).reshape(t, nq + nkv, d).to(qkv.dtype)
    v = qkv[:, nq + nkv:]
    new_qkv = torch.cat([qk, v], dim=1)
    entry = torch.cat([qk[:, nq:], v], dim=-1)                    # [T, nkv, 256]
    flat = kv_cache.permute(0, 2, 1, 3).reshape(nb * bs, nkv, 2 * d)
    rows = torch.arange(nb * bs, device=kv_cache.device)
    for i in range(t):
        flat = torch.where((rows == slot_mapping[i]).reshape(-1, 1, 1), entry[i].unsqueeze(0), flat)
    return new_qkv, flat.reshape(nb, bs, nkv, 2 * d).permute(0, 2, 1, 3)
