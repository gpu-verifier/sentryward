# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/mlaKernels.cu#L459-L673
"""TRT-LLM MLA context RoPE + QKV assign (non-absorption, bf16 paged cache): GPT-J (interleaved pair) rotary with the
(cos, sin) table at position t: q[t, h, 128:] and the latent k_pe[t] = latent_cache[t, 512:] are rotated; k[t, h, 128:] =
rot(k_pe[t]) for every head; the paged cache gets [latent_cache[t, :512], rot(k_pe[t])] at block table[t // 32], row t % 32."""
import torch


def _rot(x, cs):
    # x [..., 64] (pairs (2i, 2i+1)), cs [T, 32, 2] -> broadcast over the middle dims
    xf = x.float().reshape(*x.shape[:-1], 32, 2)
    c, s = cs[..., 0], cs[..., 1]
    a, b = xf[..., 0], xf[..., 1]
    return torch.stack([a * c - b * s, a * s + b * c], dim=-1).reshape(x.shape).to(torch.bfloat16)


def reference(q, k, latent_cache, cos_sin_cache, kv_pool, kv_block_offsets):
    T, HN, D = q.shape
    cs = cos_sin_cache[:T, :32, :]     # [T, 32, (cos, sin)]
    q_out = _rot(q[..., 128:], cs.unsqueeze(1))                                  # rope columns of q
    kpe = _rot(latent_cache[:, 512:], cs)                                        # [T, 64]
    k_out = kpe.unsqueeze(1) + torch.zeros_like(k[..., 128:])                    # rope columns of k (all heads)
    nblk = (T + 31) // 32
    rows = torch.cat([latent_cache[:, :512], kpe], dim=-1)
    if nblk * 32 > T:   # partial last block: rows past T keep the pool contents
        rows = torch.cat([rows, torch.zeros(nblk * 32 - T, 576, dtype=rows.dtype, device=rows.device)])
    rows = rows.reshape(nblk, 32, 576)
    NB = kv_pool.shape[0]
    blocks = torch.arange(NB, device=kv_pool.device).reshape(NB, 1, 1)
    pool = kv_pool
    for j in range(nblk):
        valid = (torch.arange(32, device=kv_pool.device) < T - 32 * j).reshape(1, 32, 1)
        pool = torch.where((blocks == kv_block_offsets[0, 0, j]) & valid, rows[j].unsqueeze(0), pool)
    return q_out, k_out, pool
