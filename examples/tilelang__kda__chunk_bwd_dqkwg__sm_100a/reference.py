# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/chunk_bwd_dqkwg.py#L89-L181 (chunk_bwd_dqkwg kernel body; upstream reference
# examples/kda/FLA_KDA/fla_chunk_inter.py#L30-L138 chunk_kda_bwd_kernel_inter, compared in run_test L208-L230).
# Config of the compiled PTX: B=1, S=512, H=4, DK=DV=128, chunk 64, scale 1.0, all f32 (main() L250-L270 with S=512, H=4;
# default tiles block_DK=block_DV=32, threads 32). Per 64-token chunk n of (b, h), rows s, key column k, value column v:
#   dq[s,k] = scale * exp2(g[s,k]) * sum_v do[s,v] h[n,k,v]
#   dk[s,k] = exp2(g[last,k] - g[s,k]) * sum_v v[s,v] dh[n,k,v]
#   dw[s,k] = -sum_v dv[s,v] h[n,k,v]
#   dg[s,k] = q*dq - k*dk + [s == last] * (sum_s' dk[s',k] k[s',k] + exp2(g[last,k]) * sum_v h[n,k,v] dh[n,k,v])
import torch

C = 64
SCALE = 1.0


def chunks(x):
    """[B, S, H, D] -> [B, NT, H, C, D] (f32)"""
    b, s, h, d = x.shape
    return x.float().reshape(b, s // C, C, h, d).permute(0, 1, 3, 2, 4)


def unchunk(x):
    """[B, NT, H, C, D] -> [B, S, H, D]"""
    b, n, h, c, d = x.shape
    return x.permute(0, 1, 3, 2, 4).reshape(b, n * c, h, d)


def reference(Q, K, V, G, h, dv, DO, Dh):
    q, k, v, g, dvv, do = chunks(Q), chunks(K), chunks(V), chunks(G), chunks(dv), chunks(DO)
    hh, dh = h.float(), Dh.float()                                  # [B, NT, H, DK, DV]
    gn = g.select(-2, C - 1)                                        # [B, NT, H, DK], last token of the chunk
    dq = (do @ hh.transpose(-1, -2)) * SCALE * torch.exp2(g)
    dk = (v @ dh.transpose(-1, -2)) * torch.exp2(gn.unsqueeze(-2) - g)
    dw = -(dvv @ hh.transpose(-1, -2))
    pp = (dk * k).sum(-2) + (hh * dh).sum(-1) * torch.exp2(gn)      # [B, NT, H, DK]
    last = (torch.arange(C, device=Q.device) == C - 1).reshape(C, 1)
    dg = q * dq - k * dk + torch.where(last, pp.unsqueeze(-2), 0.0)
    return unchunk(dq), unchunk(dk), unchunk(dw), unchunk(dg)
