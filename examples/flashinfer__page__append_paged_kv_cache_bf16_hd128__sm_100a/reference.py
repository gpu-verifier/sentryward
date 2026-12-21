# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/page.cuh
"""FlashInfer append_paged_kv_cache (AppendPagedKVCacheKernel, NHD): for every appended token i of request b = batch_indices[i]
at position p = positions[i]: page = kv_indices[kv_indptr[b] + p // page_size], entry = p % page_size,
k_cache[page, entry] = append_key[i], v_cache[page, entry] = append_value[i]. Here one request, positions 0..18, page size 16.
"""
import torch

NNZ, PS = 19, 16


def reference(k_cache, v_cache, kv_indices, append_key, append_value):
    pages = torch.arange(k_cache.shape[0], device=k_cache.device).reshape(-1, 1, 1, 1)
    ents = torch.arange(PS, device=k_cache.device).reshape(1, -1, 1, 1)
    k, v = k_cache, v_cache
    for p in range(NNZ):
        hit = (pages == kv_indices[p // PS].long()) & (ents == p % PS)
        k = torch.where(hit, append_key[p].unsqueeze(0).unsqueeze(0), k)
        v = torch.where(hit, append_value[p].unsqueeze(0).unsqueeze(0), v)
    return k, v
