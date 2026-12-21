# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/csrc/cake_fmha_context_bf16/cake_fmha_context_bf16_4621c524ebfd2b2bb926_kernel.cu
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/cake_fmha.py
"""Paged causal context attention (TRT-LLM context API semantics), bf16, HND paged KV, bottom-right causal mask.

Q [4*511, 10, 128] (request b owns rows 511b .. 511b+510); K, V [256 pages, 2 kv heads, 32, 128]; block_tables [4, 64].
Key k of request b (k < 2047) is cache[block_tables[b, k // 32], kv_head, k % 32]; q head h uses kv head h // 5.
    O[t, h] = sum_{k <= t + (2047 - 511)} 2^(s_k) V_k / sum 2^(s_k),  s_k = softmax_scale_log2 * <Q[t, h], K_k>
(the kernel's exp2 softmax with scale * log2e; the running max cancels).
"""
import torch


def reference(Q, K, V, block_tables, softmax_scale_log2):
    tokens, heads, dim = Q.shape
    pages, kv_heads, page_size, _ = K.shape
    batch, ppr = block_tables.shape
    q_len = tokens // batch
    kv_len = 2047
    span = ppr * page_size
    group = heads // kv_heads
    idx = block_tables.long().reshape(-1)

    def gather(cache):
        g = cache.index_select(0, idx).reshape(batch, ppr, kv_heads, page_size, dim)
        return g.permute(0, 2, 1, 3, 4).reshape(batch, kv_heads, 1, span, dim).float()    # [b, kvh, 1, k, d]

    key, value = gather(K), gather(V)
    q = Q.float().reshape(batch, q_len, kv_heads, group, dim).permute(0, 2, 3, 1, 4)       # [b, kvh, g, t, d]
    score = (q @ key.transpose(-1, -2)) * softmax_scale_log2                               # [b, kvh, g, t, k]
    t = torch.arange(q_len, device=Q.device).reshape(q_len, 1)
    k = torch.arange(span, device=Q.device).reshape(1, span)
    keep = (k <= t + (kv_len - q_len)) & (k < kv_len)
    weight = torch.where(keep, torch.exp2(score), 0.0)
    out = (weight @ value) / weight.sum(dim=-1, keepdim=True)                              # [b, kvh, g, t, d]
    return out.permute(0, 3, 1, 2, 4).reshape(tokens, heads, dim).to(torch.bfloat16)
