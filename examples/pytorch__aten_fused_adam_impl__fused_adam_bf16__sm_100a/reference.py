# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/fused_adam_utils.cuh
# Adam (ORIGINAL, weight_decay 0, no amsgrad, not maximize), float math, bf16 state: with b1 = 0.9, b2 = 0.999, lr = 1e-3, eps = 1e-8,
# m' = b1 m + (g - b1 g); v' = b2 v + (g g - b2 g g); bc1 = 1 - b1^step; bc2 = 1 - b2^step;
# p' = p - (lr / bc1) * m' / (sqrt(v') / sqrt(bc2) + eps).
import torch

B1, B2, LR, EPS = 0.9, 0.999, 1e-3, 1e-8


def _one(p, g, m, v, step):
    p, g, m, v = p.float(), g.float(), m.float(), v.float()
    s = step[0]
    m2 = B1 * m + (g - B1 * g)
    v2 = B2 * v + (g * g - B2 * (g * g))
    bc1 = 1 - torch.pow(B1, s)
    bc2 = 1 - torch.pow(B2, s)
    p2 = p - (LR / bc1) * m2 / (v2.sqrt() / bc2.sqrt() + EPS)
    return p2.to(torch.bfloat16), m2.to(torch.bfloat16), v2.to(torch.bfloat16)


def reference(p0, p1, p2, p3, g0, g1, g2, g3, m0, m1, m2, m3, v0, v1, v2, v3, step0, step1, step2, step3):
    r = [_one(*a) for a in zip((p0, p1, p2, p3), (g0, g1, g2, g3), (m0, m1, m2, m3), (v0, v1, v2, v3), (step0, step1, step2, step3))]
    return tuple(x[0] for x in r) + tuple(x[1] for x in r) + tuple(x[2] for x in r)
