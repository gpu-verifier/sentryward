# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/cute_dsl/sparse/bsa_attn_sm100_blk128.py
"""Block-sparse attention forward (BSA blk128, block_sparse_num 8): for head h and Q block i (128 rows), attend to the
KV blocks block_index[0, h, i, 0..7] (128 keys each). Scores use exp2(scale_log2 * q.k) (the kernel's scale_log2 =
softmax_scale * log2 e); the common row max cancels under ideal-real semantics, as in the corpus attention reference."""
import torch


def reference(q, k, v, block_index, scale_log2):
    b, s, h, d = q.shape
    nb = s // 128
    nsp = 8
    qb = q[0].float().reshape(nb, 128, h, d).permute(2, 0, 1, 3)                    # [h, i, r, d]
    kb = k[0].float().reshape(nb, 128, h, d).permute(2, 0, 1, 3).reshape(h * nb, 128, d)
    vb = v[0].float().reshape(nb, 128, h, d).permute(2, 0, 1, 3).reshape(h * nb, 128, d)
    idx = block_index[0, :, :, :nsp].long()                                         # [h, i, j]
    flat = (torch.arange(h, device=q.device).reshape(h, 1, 1) * nb + idx).reshape(-1)
    ks = kb[flat].reshape(h, nb, nsp * 128, d)
    vs = vb[flat].reshape(h, nb, nsp * 128, d)
    score = (qb @ ks.transpose(-1, -2)) * scale_log2                                  # [h, i, r, 1024]
    weight = torch.exp2(score)
    out = (weight @ vs) / weight.sum(dim=-1, keepdim=True)                           # [h, i, r, d]
    return out.permute(1, 2, 0, 3).reshape(1, s, h, d).to(q.dtype)
