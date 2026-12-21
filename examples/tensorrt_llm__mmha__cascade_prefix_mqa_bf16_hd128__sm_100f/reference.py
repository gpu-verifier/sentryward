# Source (pinned): NVIDIA/TensorRT-LLM bfc62e8e33436c4846ce0787d63aef964ad322d5
#   cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/cascadeAttentionKernel.h L34-L73: Cascade Inference
#   (flashinfer.ai/2024/02/02/cascade-inference.html) for beam-search decode; phase 1 = every beam's query attends to
#   the shared prompt KV [0, L_p); phase 2 merges that partial state with the per-beam suffix ("numerically stable
#   online-softmax merge").
#   cascadeAttentionKernel.cu: phase 1 cascade_prefix_mqa_kernel L258-L685 (Q of seq req*beam + b, head h, row
#   stride params.stride, L347-L380; NeoX rope of Q with the cos/sin cache row q_pos = length_per_sample[req*beam] - 1,
#   rounded to T, L382-L413, helpers L148-L188; keys/values of sequence req*beam (beam 0, L304-L305) at
#   tokens [0, input_lengths[req*beam]) (L296, L424), kv head h * num_kv_heads / num_heads (L303); logits * inv_sqrt_dh
#   (L510-L519); statistics m (running max of the scaled logits, init -FLT_MAX) and l (sum of exp(logit - m), init 0),
#   base e (L341-L345, L521-L571); partial_out[(req*beam + b) * num_heads + h][d] = O, partial_m / partial_l likewise
#   (L633-L683)).
#   The consumer, cascade_suffix_decode_kernel's merge (L922-L963), defines what the three buffers mean:
#   out = (O_p e^(m_p - M) + O_s e^(m_s - M)) / (l_p e^(m_p - M) + l_s e^(m_s - M)), M = max(m_p, m_s), and
#   out = O_p / l_p when the suffix is empty: O is the UNNORMALIZED sum_t exp(s_t - m) V_t with the same m as l.
#   Launcher launch_cascade_attention L1117-L1201 (phase 1 L1162-L1186, grid (num_heads, num_requests, ceil(beam / 16))).
#   Paged layout: kvCacheUtils.h KVBlockArray (block table [seq, K/V, block], block = [kv heads, 32 tokens, Dh]).
"""Cascade attention phase 1 (TRT-LLM): shared-prefix attention partial state of each beam (Llama-3-8B, beam 4).

For seq b (beam b of request 0), q head h (kv head h // 4), prompt tokens t in [0, 128) of beam 0's paged KV:
  qr[b, h]  = bf16(rope_neox(q[b, h], cos/sin cache row 136))
  s[b,h,t]  = (qr[b, h] . K[h // 4, t]) * inv_sqrt_dh
  m[b, h]   = max_t s[b, h, t]                         -> cascade_partial_max
  l[b, h]   = sum_t exp(s[b, h, t] - m[b, h])          -> cascade_partial_sum
  O[b, h]   = sum_t exp(s[b, h, t] - m[b, h]) V[h // 4, t]   (unnormalized)   -> cascade_partial_out
Ideal-real semantics: no tile split, no rounding of the probabilities (the kernel's per-16-token online rescaling and its
bf16 P tile are its own arithmetic, not part of the state's definition). The bf16 rounding of the rotated query is kept
(upstream's explicit T cast of Q_smem, as in the MMHA test reference).
Scope (input): input_lengths = 128 and length_per_sample = 137 for every beam (shape_arrays), so q_pos = 136 and the
prefix covers block-table columns 0..3 of beam 0; the block table holds distinct pool blocks in [0, 1023].
"""
import torch

SEQ, HQ, HKV, D = 4, 32, 8, 128
PREFIX = 128
POS = 136
TPB = 32


def rope(x, cs):
    xf = x.float()
    x1, x2 = xf[..., :D // 2], xf[..., D // 2:]
    cos, sin = cs[:, 0], cs[:, 1]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(torch.bfloat16)


def reference(q, kv_pool, kv_block_offsets, rotary_cos_sin, inv_sqrt_dh):
    qr = rope(q, rotary_cos_sin[POS])                                          # [SEQ, HQ, D] bf16
    nblk = PREFIX // TPB

    def prefix(kv):                                                            # beam 0's prompt tokens
        blocks = kv_block_offsets[0, kv, :nblk].long()                         # [4]
        return kv_pool[blocks].permute(1, 0, 2, 3).reshape(HKV, PREFIX, D).float()

    keys, values = prefix(0), prefix(1)                                        # [HKV, PREFIX, D]
    query = qr.float().reshape(SEQ, HKV, HQ // HKV, D)
    s = torch.einsum("bkgd,ktd->bkgt", query, keys) * inv_sqrt_dh             # [SEQ, HKV, 4, PREFIX]
    m = s.amax(dim=-1)
    p = torch.exp(s - m.unsqueeze(-1))
    l = p.sum(dim=-1)
    o = torch.einsum("bkgt,ktd->bkgd", p, values)
    return o.reshape(SEQ, HQ, D), m.reshape(SEQ, HQ), l.reshape(SEQ, HQ)
