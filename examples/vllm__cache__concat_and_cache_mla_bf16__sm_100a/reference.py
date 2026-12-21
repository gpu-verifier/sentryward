# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/cache_kernels.cu (concat_and_cache_mla_kernel)
#         tests/kernels/attention/test_cache.py test_concat_and_cache_mla (reference: cache[block, offset] = cat(kv_c, k_pe))
"""vLLM concat_and_cache_mla (auto dtype): kv_cache[s // bs, s % bs] = [kv_c[t] | k_pe[t]], s = slot_mapping[t]; other rows unchanged."""
import torch


def reference(kv_c, k_pe, kv_cache, slot_mapping):
    nb, bs, w = kv_cache.shape
    entry = torch.cat([kv_c, k_pe], dim=-1)
    flat = kv_cache.reshape(nb * bs, w)
    rows = torch.arange(nb * bs, device=kv_cache.device)
    for t in range(slot_mapping.shape[0]):
        flat = torch.where((rows == slot_mapping[t]).reshape(-1, 1), entry[t].unsqueeze(0), flat)
    return flat.reshape(nb, bs, w)
