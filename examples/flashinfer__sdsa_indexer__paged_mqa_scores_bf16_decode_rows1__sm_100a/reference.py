# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/sdsa/indexer.py
"""flashinfer.sdsa.indexer_scores (one query head, bf16, decode, 1 row per group, requests[g] = g):
scores[g, k] = query[g] . key_cache[block_table[g, k // 64], k % 64] for k < context_lengths[g] (= 8192 here)."""
import torch


def reference(query, key_cache, block_table):
    b, blocks = block_table.shape
    page, d = key_cache.shape[1], key_cache.shape[2]
    keys = key_cache[block_table.reshape(-1).long()].reshape(b, blocks * page, d).float()   # [g, k, d]
    return (keys * query.float().unsqueeze(1)).sum(dim=-1)
