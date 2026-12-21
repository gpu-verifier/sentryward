# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/cutlass_mla.cuh
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/attention/blackwell/kernel/sm100_fmha_mla_tma_warpspecialized.hpp
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/attention/test_deepseek_mla.py
"""CUTLASS SM100 MLA decode (absorbed form), paged, page_size 128, one page and 128 keys per request, split_kv 1, bf16.

q_absorbed [B, H=128, 576] = (q_nope 512 | q_pe 64); ckv_kpe_cache [pages, 128, 576] = (ckv 512 | kpe 64);
page_table [B, 1]. Key k of request b is row k of page page_table[b, 0]; V is the latent part (first 512) of the same row.
    o[b, h] = sum_k 2^(s_k) v_k / sum_k 2^(s_k),  s_k = softmax_scale * log2e_f32 * <q[b, h], kv[b, k]>
(the kernel's exp2(scale * log2e * (s - max)); the running max cancels). output_scale = 1, no LSE output.
Test reference: BatchMLAPagedAttentionWrapper (fa2) with sm_scale 1/sqrt(128 + 64).
"""
import torch

LOG2E_F32 = 1.44269502162933349609375  # static_cast<float>(M_LOG2E)


def reference(q_absorbed, ckv_kpe_cache, page_table, softmax_scale):
    batch, heads, dim = q_absorbed.shape
    pages, page_size, _ = ckv_kpe_cache.shape
    latent = 512
    rows = page_table.reshape(-1).long()
    kv = ckv_kpe_cache.index_select(0, rows).reshape(batch, page_size, dim).float()      # [B, K, 576]
    score = (q_absorbed.float() @ kv.transpose(-1, -2)) * softmax_scale * LOG2E_F32     # [B, H, K]
    weight = torch.exp2(score)
    out = (weight @ kv[..., :latent]) / weight.sum(dim=-1, keepdim=True)
    return out.to(torch.bfloat16)
