# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/csrc/layer_norm/ln_bwd_kernels.cuh
"""ln_bwd_kernel, post-norm LayerNorm backward without residual / dropout / scales, fp32 compute.
y = rs * (x - mu); dy = gamma * dz; mdy = sum(dy) / cols; mdyy = sum(dy * y) / cols; dx0 = bf16(rs * (dy - (mdyy * y + mdy))).
Per-CTA weight-gradient partials of the persistent row loop (296 CTAs, rows i and i + 296):
dbeta_part[i] = sum dz, dgamma_part[i] = sum dz * y.
"""
import torch


def reference(dz, x, mu, rs, gamma):
    rows, cols = x.shape
    ctas = 296
    y = rs.unsqueeze(-1) * (x.float() - mu.unsqueeze(-1))
    dzf = dz.float()
    dy = gamma.float() * dzf
    mdy = dy.sum(dim=-1) * (1.0 / cols)
    mdyy = (dy * y).sum(dim=-1) * (1.0 / cols)
    dx0 = rs.unsqueeze(-1) * (dy - (mdyy.unsqueeze(-1) * y + mdy.unsqueeze(-1)))
    pad = torch.zeros((2 * ctas - rows, cols), dtype=torch.float32, device=x.device)
    dbeta = torch.cat([dzf, pad], dim=0).reshape(2, ctas, cols).sum(dim=0)
    dgamma = torch.cat([dzf * y, pad], dim=0).reshape(2, ctas, cols).sum(dim=0)
    return dx0.to(torch.bfloat16), dbeta, dgamma
