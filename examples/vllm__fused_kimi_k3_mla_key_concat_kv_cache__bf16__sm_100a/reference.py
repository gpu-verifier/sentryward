# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu
"""vLLM Kimi-K3 MLA prefill epilogue (bf16, RoPE applied).

GPT-J RoPE on a 64-wide rope part: pair i uses (x[2i], x[2i+1]), cos = cs[p, i], sin = cs[p, 32 + i] (p = position_ids[t]).
  q[t, h, 128:192] is rotated in place (dims 0..127 unchanged);
  k_out[t, h] = [k_nope[t, h] | rope(k_pe[t])];
  k_cache[slot // 64, slot % 64] = [kv_c[t] | rope(k_pe[t])] for slot = slot_mapping[t]; other cache rows unchanged.
"""
import torch


def _rope(x, cs):
    even, odd = x[..., 0::2].float(), x[..., 1::2].float()
    cos, sin = cs[..., :32], cs[..., 32:]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).reshape(x.shape).to(x.dtype)


def reference(q, k_nope, k_pe, kv_c, k_cache, slot_mapping, position_ids, cos_sin_cache):
    t, h, _ = q.shape
    cs = cos_sin_cache[position_ids].float()                      # [T, 64]
    q_new = torch.cat([q[..., :128], _rope(q[..., 128:], cs.unsqueeze(1))], dim=-1)
    pe = _rope(k_pe, cs)                                          # [T, 64]
    k_out = torch.cat([k_nope, torch.stack([pe] * h, dim=1)], dim=-1)
    latent = torch.cat([kv_c, pe], dim=-1)                        # [T, 576]
    nb, bs, w = k_cache.shape
    flat = k_cache.reshape(nb * bs, w)
    rows = torch.arange(nb * bs, device=k_cache.device)
    for i in range(t):
        flat = torch.where((rows == slot_mapping[i]).reshape(-1, 1), latent[i].unsqueeze(0), flat)
    return q_new, k_out, flat.reshape(nb, bs, w)
