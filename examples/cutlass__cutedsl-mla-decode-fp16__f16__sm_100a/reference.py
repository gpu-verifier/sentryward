# Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/attention/mla/mla_decode_fp16.py
# torch_reference_mla (L3897-L3959): q = cat(q_latent, q_rope), k = cat(c_latent, c_rope) gathered by page_table, v = c_latent;
# o = SDPA(q, k, v, scale=softmax_scale) * output_scale; lse = max(s) * softmax_scale_log2 + log2(sum exp2((s - max) * softmax_scale_log2))
# (base-2 LSE, s = q.k unscaled). The kernel receives softmax_scale_log2 = softmax_scale * log2(e). batch 1, s_q 1, one page of 128.
import math
import torch

LOG2E = math.log2(math.e)


def reference(q_latent, q_rope, c_latent, c_rope, page_table, softmax_scale_log2, output_scale):
    ps = c_latent.shape[0] // 1
    q = torch.cat([q_latent, q_rope], dim=-1).float()                                        # [H, 576]
    k_pages = torch.cat([c_latent, c_rope], dim=-1).float().reshape(-1, ps, q.shape[-1])      # [pages, page, 576]
    v_pages = c_latent.float().reshape(-1, ps, c_latent.shape[-1])
    idx = page_table.reshape(-1).long()
    k = k_pages[idx].reshape(-1, q.shape[-1])                                                # [s_k, 576]
    v = v_pages[idx].reshape(-1, c_latent.shape[-1])
    s = q @ k.T                                                                              # [H, s_k]
    m = s.amax(dim=-1, keepdim=True)
    p = torch.exp2((s - m) * softmax_scale_log2)
    den = p.sum(dim=-1, keepdim=True)
    o = (p / den) @ v * output_scale
    lse = m[:, 0] * softmax_scale_log2 + torch.log(den[:, 0]) * LOG2E
    return o.to(torch.float16), lse
