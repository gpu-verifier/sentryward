# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/attention/prims_ts/context.py
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/attention/prims_ts/kernels/fmha_context/fmha_kernel.py
"""PrimTS context attention (prefill), causal, GQA (32 qo / 8 kv heads), bf16, BSHD.

Q, O: [b, s_q, 32, 128]; K, V: [b, s_k, 8, 128]; qo head h uses kv head h // 4.
Causal with q_offset = s_k - s_q (0 here): key j is kept iff j <= i + q_offset.
    O[b, i, h] = output_scale * sum_{j kept} 2^(t_ij) V[b, j] / sum_{j kept} 2^(t_ij),  t_ij = scale_log2 * <Q[b,i,h], K[b,j]>
scale_log2 = f32(softmax_scale) * f32(log2 e), the kernel's runtime operand. The running maximum cancels in ideal-real arithmetic.
"""
import torch


def reference(Q, K, V, scale_log2, output_scale):
    b, sq, hq, d = Q.shape
    _, sk, hk, _ = K.shape
    g = hq // hk
    q = Q.float().permute(0, 2, 1, 3).reshape(b, hk, g, sq, d)
    k = K.float().permute(0, 2, 3, 1).reshape(b, hk, 1, d, sk)
    v = V.float().permute(0, 2, 1, 3).reshape(b, hk, 1, sk, d)
    t = (q @ k) * scale_log2                                    # [b, hk, g, i, j]
    row = torch.arange(sq, device=Q.device).reshape(sq, 1)
    col = torch.arange(sk, device=Q.device).reshape(1, sk)
    t = torch.where(col <= row + (sk - sq), t, -float("inf"))
    w = torch.exp2(t)
    o = (w @ v) / w.sum(dim=-1, keepdim=True) * output_scale
    return o.reshape(b, hq, sq, d).permute(0, 2, 1, 3).to(torch.bfloat16)
