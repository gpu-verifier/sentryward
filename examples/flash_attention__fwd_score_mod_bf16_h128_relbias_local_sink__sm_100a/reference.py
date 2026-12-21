# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_fwd_sm100.py
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/softmax.py#L47-L76
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/tests/cute/score_mod_definitions.py#L45-L48
"""FA4 forward with score_mod_rel_bias, local window (256, 0) and a learnable sink (no LSE output).
score(i, k) = softmax_scale * q_i.k_k + |i - k|, kept for i - 256 <= k <= i (seqlen_q == seqlen_k);
weights exp2(score * log2 e); the sink adds exp2(sink_h * log2 e) to the normalizer only. O = bf16(sum w v / total).
Q/K/V (b, h, s, d); the row maximum cancels under ideal-real semantics.
"""
import math
import torch

LOG2_E = math.log2(math.e)


def reference(Q, K, V, sink, softmax_scale):
    rows, cols = Q.shape[2], K.shape[2]
    qi = torch.arange(rows, device=Q.device).reshape(rows, 1)
    kj = torch.arange(cols, device=Q.device).reshape(1, cols)
    bias = torch.abs(qi - kj).to(torch.float32)
    score = (Q.float() @ K.float().transpose(-1, -2)) * softmax_scale + bias
    keep = (kj <= qi) & (kj >= qi - 256)
    weight = torch.where(keep, torch.exp2(score * LOG2_E), torch.zeros_like(score))
    total = weight.sum(dim=-1, keepdim=True) + torch.exp2(sink.float() * LOG2_E).reshape(1, -1, 1, 1)
    return ((weight @ V.float()) / total).to(torch.bfloat16)
