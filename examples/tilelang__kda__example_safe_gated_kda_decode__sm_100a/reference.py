# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/example_safe_gated_kda_decode.py (safe_gated_kda_decode_reference, the example's torch
# reference; lower_bound -5, scale key_dim^-0.5, num_q_heads 8). State indices are the fixed input [5, 0, 1, 3].
"""One safe-gated KDA decode step per (request, value head) with slot s = StateIndices[b]:
q, k = L2-normalised (eps 1e-6) packed heads, q *= scale; decay = exp(-5 sigmoid(exp(A_log) (a + dt_bias)));
S = State[s] * decay; delta = (v - S k) sigmoid(b); S += delta k^T; out = S q; State[s] = S (in place)."""
import torch

SLOTS = (5, 0, 1, 3)


def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))


def reference(MixedQKV, A, B, A_log, DTBias, State):
    nslots, hv, dv, dk = State.shape
    batch = MixedQKV.shape[0]
    hq = 8
    q = MixedQKV[:, :hq * dk].reshape(batch, hq, dk).float()
    k = MixedQKV[:, hq * dk:2 * hq * dk].reshape(batch, hq, dk).float()
    v = MixedQKV[:, 2 * hq * dk:].reshape(batch, hv, dv).float()
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (dk ** -0.5)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    g = A.float().reshape(batch, hv, dk) + DTBias.float().reshape(1, hv, dk)
    decay = torch.exp(-5.0 * sigmoid(torch.exp(A_log.float()).reshape(1, hv, 1) * g))   # [batch, hv, dk]
    beta = sigmoid(B.float())                                                           # [batch, hv]
    grp = hv // hq
    outs, new = [], {}
    for bi, s in enumerate(SLOTS):
        kk = k[bi].repeat_interleave(grp, 0) if grp > 1 else k[bi]                           # [hv, dk]
        qq = q[bi].repeat_interleave(grp, 0) if grp > 1 else q[bi]
        st = State[s].float() * decay[bi].unsqueeze(1)                                       # [hv, dv, dk]
        delta = (v[bi] - (st * kk.unsqueeze(1)).sum(-1)) * beta[bi].unsqueeze(-1)            # [hv, dv]
        st = st + delta.unsqueeze(-1) * kk.unsqueeze(1)
        outs.append((st * qq.unsqueeze(1)).sum(-1))                                          # [hv, dv]
        new[s] = st
    out = torch.stack(outs, 0).unsqueeze(1).to(torch.bfloat16)                               # [batch, 1, hv, dv]
    state = torch.stack([new[i] if i in new else State[i].float() for i in range(nslots)], 0)
    return out, state
