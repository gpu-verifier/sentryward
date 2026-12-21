# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_bwd_sm100.py
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/utils.py#L220-L240
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/bwd_accum_tile.py#L35-L47
"""FA4 SM100 backward main kernel with softcap 30 (as score_mod / score_mod_bwd), non-causal, 2-CTA, h_q = h_kv.
z = softmax_scale * Q K^T; s = 30 tanh(z / 30); P = exp2(s * log2 e - LSE_log2);
dS = P * (dO V^T - dPsum) * (1 - tanh(z / 30)^2); P, dS rounded to bf16 for the MMAs;
dV = P^T dO, dK = softmax_scale * dS^T Q (bf16 outputs), dQaccum += dS K (fp32, unscaled; postprocess scales).
tanh is written (e^{2x} - 1) / (e^{2x} + 1).
dQaccum is returned in the 2-CTA tile order (b, h, m_block, r1, c1, c2, r0, c0): row = 64 r1 + r0, col = 64 c2 + 4 c1 + c0.
"""
import math
import torch

LOG2_E = math.log2(math.e)
SOFTCAP = 30.0


def _tanh(x):
    e = torch.exp(2.0 * x)
    return (e - 1.0) / (e + 1.0)


def reference(Q, K, V, dO, LSE, dPsum, dQaccum, softmax_scale):
    b, h, s, d = Q.shape
    z = (Q.float() @ K.float().transpose(-1, -2)) * softmax_scale
    t = _tanh(z / SOFTCAP)
    p = torch.exp2(SOFTCAP * t * LOG2_E - LSE.unsqueeze(-1))
    ds = p * ((dO.float() @ V.float().transpose(-1, -2)) - dPsum.unsqueeze(-1)) * (1.0 - t * t)
    pb = p.to(Q.dtype).float()
    dsb = ds.to(Q.dtype).float()
    dq = dsb @ K.float()
    dk = ((dsb.transpose(-1, -2) @ Q.float()) * softmax_scale).to(Q.dtype)
    dv = (pb.transpose(-1, -2) @ dO.float()).to(Q.dtype)
    packed = dq.reshape(b, h, s // 128, 2, 64, 2, 16, 4).permute(0, 1, 2, 3, 6, 5, 4, 7)
    return dQaccum + packed, dk, dv
