# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/unfusedAttentionKernels/unfusedAttentionKernels_2_template.h
# (mmha::apply_rotary_embedding_gptneox, kvCacheUtils.h KVBlockArray)
"""TRT-LLM context QKV preprocessing (no bias): NeoX RoPE on Q and K from the cos/sin cache, Q to the separate Q buffer,
K and V into the paged bf16 KV cache.

NeoX with coef (cos, sin) = cache[pos, d mod 64]: d < 64: x' = cos x[d] - sin x[d + 64]; d >= 64: x' = cos x[d] + sin x[d - 64]
(fp32, rounded to bf16). Paged cache: K of token t goes to pool block block_offsets[0, 0, t // 32], V to
block_offsets[0, 1, t // 32]; block layout [kv_heads, 32, 128]. One request, positions 0..16.
"""
import torch

H, HKV, D, TPB = 2, 1, 128, 32


def _rope(x, cos, sin):
    # x [T, h, D] fp32, cos/sin [T, 1, D/2]
    a, b = x[..., :D // 2], x[..., D // 2:]
    return torch.cat([cos * a - sin * b, cos * b + sin * a], dim=-1)


def reference(qkv_input, kv_pool, block_offsets, rotary_cos_sin):
    T = qkv_input.shape[0]
    x = qkv_input.float()
    q = x[:, :H * D].reshape(T, H, D)
    k = x[:, H * D:(H + HKV) * D].reshape(T, HKV, D)
    v = qkv_input[:, (H + HKV) * D:].reshape(T, HKV, D)
    cos = rotary_cos_sin[:T, :, 0].unsqueeze(1)
    sin = rotary_cos_sin[:T, :, 1].unsqueeze(1)
    q_out = _rope(q, cos, sin).to(torch.bfloat16).reshape(T, H * D)
    k_r = _rope(k, cos, sin).to(torch.bfloat16)
    nblk = (T + TPB - 1) // TPB
    pad = nblk * TPB - T                                              # slots of the last block past the last token
    kb = torch.nn.functional.pad(k_r, (0, 0, 0, 0, 0, pad)).reshape(nblk, TPB, HKV, D).permute(0, 2, 1, 3)   # [blk, kvh, slot, D]
    vb = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, pad)).reshape(nblk, TPB, HKV, D).permute(0, 2, 1, 3)
    P = kv_pool.shape[0]
    ids = torch.arange(P, device=kv_pool.device).reshape(-1, 1, 1, 1)
    slot = torch.arange(TPB, device=kv_pool.device).reshape(1, 1, TPB, 1)
    pool = kv_pool
    for b in range(nblk):
        # K slots past the last token keep the pool; V slots past it are zeroed (zeroPagedVCacheTail; vb is 0 there)
        kmix = torch.where(slot < T - b * TPB, kb[b].unsqueeze(0), pool)
        pool = torch.where(ids == block_offsets[0, 0, b], kmix, pool)
        pool = torch.where(ids == block_offsets[0, 1, b], vb[b].unsqueeze(0), pool)
    return q_out, pool
