# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/linear_attention/example_mamba_chunk_state.py (ref_program; einsum written as matmul)
"""states[b, c, h, p, n] = sum_l B[b, c*L + l, 0, n] * f16(exp(dA[b,h,c,L-1] - dA[b,h,c,l])) * dt[b,h,c,l] * x[b, c*L + l, h, p]."""
import torch


def reference(B, x, dt, dA_cumsum):
    b, s, h, p = x.shape
    n = B.shape[-1]
    nc, L = dt.shape[2], dt.shape[3]
    decay = torch.exp(dA_cumsum.float()[:, :, :, L - 1:] - dA_cumsum.float()).to(torch.float16).float()   # [b, h, c, l]
    w = decay * dt.float()                                                                        # [b, h, c, l]
    xx = x.float().reshape(b, nc, L, h, p).permute(0, 1, 3, 4, 2)                                 # [b, c, h, p, l]
    xx = xx * w.permute(0, 2, 1, 3).reshape(b, nc, h, 1, L)
    bb = B.float().reshape(b, nc, L, n).reshape(b, nc, 1, L, n)                                    # ngroups 1
    return (xx @ bb).to(torch.float16)                                                            # [b, c, h, p, n]
