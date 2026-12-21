# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/cache_kernels.cu (reshape_and_cache_flash_kernel)
#         tests/kernels/attention/test_cache.py test_reshape_and_cache_flash (reference: cache[block_idx, block_offset] = key / value)
"""vLLM reshape_and_cache_flash (auto dtype, NHD): key_cache[s // bs, s % bs] = key[t], value_cache[...] = value[t], s = slot_mapping[t].
Cache rows that no token names keep their contents."""
import torch


def _insert(cache, rows_value, slot):
    nb, bs, h, d = cache.shape
    flat = cache.reshape(nb * bs, h, d)
    index = torch.arange(nb * bs, device=cache.device)
    for t in range(slot.shape[0]):
        flat = torch.where((index == slot[t]).reshape(-1, 1, 1), rows_value[t].unsqueeze(0), flat)
    return flat.reshape(nb, bs, h, d)


def reference(key, value, key_cache, value_cache, slot_mapping):
    return _insert(key_cache, key, slot_mapping), _insert(value_cache, value, slot_mapping)
