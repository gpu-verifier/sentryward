# Source (upstream test reference): https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tests/unittest/_torch/attention/test_attention.py L536-L555
#   (test_attention_backend reference: new k/v written at the past length, GQA repeat_kv, q k^T / sqrt(head_dim),
#   softmax in fp32 cast back to the input dtype, then P V), with the decode-step rotary embedding of the kernel's
#   NeoX path: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderMaskedMultiheadAttentionTemplate.h
#   L1690-L1765 (pairs (x_i, x_(i+64)) rotated by the cos/sin cache row of position tlength = sequence_length - 1, L1491;
#   decoderMaskedMultiheadAttentionUtils.h rotary_embedding_coefficient L2618-L2654 uses the cache when it is given,
#   rotary_embedding_transform L2657-L2679 rounds the rotated q and k to bf16).
# Kernel: masked_multihead_attention_kernel<bf16, KVBlockArray, Dh 128, 256 threads> (Template.h); logits scaled by
#   params.inv_sqrt_dh (L2079); probabilities stored as bf16 (logits_smem Tk, L1364-L1372, L2285), fp32 output accumulation
#   (MMHA_USE_FP32_ACCUM_FOR_OUT, L65), out[bi * 32 + hi] (L2549-L2561).
"""TRT-LLM MMHA decode step (Llama-3-8B: 32 q heads, 8 kv heads, head 128, NeoX rope over the full head, bf16 paged
KV cache, beam 1). Per sequence b (length 512, i.e. 511 cached tokens and the current one at position 511):
  qr, kr = rope(q, k) with the cos/sin cache row 511, rounded to bf16;
  K = cached keys of tokens 0..510 (pool blocks kv_block_offsets[b, 0, 0..15]) and kr at token 511; V likewise with v;
  out[b, h] = bf16( bf16(softmax((qr[b, h] . K[b, h // 4]) * inv_sqrt_dh)) @ V[b, h // 4] ).
Scope (input): every sequence length is 512 (shape_arrays), so tokens 0..511 lie in table columns 0..15; the block
table holds distinct primary-pool blocks in [0, 8191] (tensor_properties). The kernel also writes kr / v into the pool
at token 511; like the upstream test, only the attention output is compared.
"""
import torch

B, HQ, HKV, D = 32, 32, 8, 128
LENGTH = 512
POS = LENGTH - 1
TPB = 32


def rope(x, cs):
    xf = x.float()
    x1, x2 = xf[..., :D // 2], xf[..., D // 2:]
    cos, sin = cs[:, 0], cs[:, 1]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(torch.bfloat16)


def reference(q, k, v, kv_pool, kv_block_offsets, rotary_cos_sin, inv_sqrt_dh):
    cs = rotary_cos_sin[POS]                                                  # [64, 2]
    qr, kr = rope(q, cs), rope(k, cs)                                         # [B, HQ, D], [B, HKV, D]
    nblk = LENGTH // TPB

    def sequence(kv):
        blocks = kv_block_offsets[:, kv, :nblk].long()                        # [B, 16]
        return kv_pool[blocks].permute(0, 2, 1, 3, 4).reshape(B, HKV, LENGTH, D)

    current = (torch.arange(LENGTH, device=q.device) == POS).reshape(1, 1, LENGTH, 1)
    keys = torch.where(current, kr.unsqueeze(2), sequence(0)).float()
    values = torch.where(current, v.unsqueeze(2), sequence(1)).float()
    query = qr.float().reshape(B, HKV, HQ // HKV, D)
    scores = (query @ keys.transpose(-1, -2)) * inv_sqrt_dh                   # [B, HKV, 4, LENGTH]
    # torch.nn.functional.softmax(..., dtype=float32) of the test, spelled out
    weights = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    probs = (weights / weights.sum(dim=-1, keepdim=True)).to(torch.bfloat16).float()
    out = probs @ values
    return out.reshape(B, HQ, D).to(torch.bfloat16)
