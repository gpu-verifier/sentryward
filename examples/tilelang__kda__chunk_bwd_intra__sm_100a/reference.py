# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kda/chunk_bwd_intra.py (tilelang_chunk_bwd_intra (KDA intra-chunk backward), f32); the TileLang kernel body defines the operator computed here.
"""Within each 64-token chunk, with E[i, j, k] = exp2(g[i, k] - g[j, k]):
  dq2_pre[i] = sum_{j <= i} dAqk[i, j] k[j] E[i, j];  dk2_pre[i] = sum_{j <= i} dAkk[i, j] k[j] E[i, j]
  dkt[i] = sum_{j >= i} (dAqk[j, i] q[j] + dAkk[j, i] beta[j] k[j]) E[j, i]
  dq2 = dq2_pre + dq;  db2[kb, i] = sum_{k in K block kb (64 wide)} dk2_pre[i, k] k[i, k]
  dk2 = dk2_pre beta + dk + dkt;  dg2 = q dq2_pre + (dk2_pre beta - dkt) k + dg."""
import torch

C = 64


def chunks(x):
    """[B, S, H, D] -> [B, H, NT, C, D]"""
    b, s, h, d = x.shape
    return x.float().reshape(b, s // C, C, h, d).permute(0, 3, 1, 2, 4)


def unchunk(x):
    """[B, H, NT, C, D] -> [B, S, H, D]"""
    b, h, n, c, d = x.shape
    return x.permute(0, 2, 3, 1, 4).reshape(b, n * c, h, d)


def ge_mask(n, strict=False, device=None):
    i = torch.arange(n, device=device).reshape(n, 1)
    j = torch.arange(n, device=device).reshape(1, n)
    return (i > j) if strict else (i >= j)


def reference(q, k, g, beta, dAqk, dAkk, dq, dk, dg):
    Q, Kc, G = chunks(q), chunks(k), chunks(g)                      # [b, h, n, C, K]
    bt = chunks(beta.unsqueeze(-1))                                  # [b, h, n, C, 1]
    aqk, akk = chunks(dAqk), chunks(dAkk)                            # [b, h, n, C(i), C(j)]
    E = torch.exp2(G.unsqueeze(-2) - G.unsqueeze(-3))               # [b, h, n, i, j, K]
    lower = ge_mask(C, device=q.device).unsqueeze(-1)                # [i, j, 1]
    kE = Kc.unsqueeze(-3) * E                                        # k[j] E[i, j]
    dq2_pre = (torch.where(lower, aqk.unsqueeze(-1), 0.0) * kE).sum(-2)
    dk2_pre = (torch.where(lower, akk.unsqueeze(-1), 0.0) * kE).sum(-2)
    # dkt[i] = sum_j [j >= i] (dAqk[j, i] q[j] + dAkk[j, i] beta[j] k[j]) E[j, i]; index (i, j) -> use transposed terms
    upper = lower.transpose(0, 1)                                    # [i, j, 1]: j >= i
    aqkT = aqk.transpose(-1, -2).unsqueeze(-1)                       # [.., i, j, 1] = dAqk[j, i]
    akkT = akk.transpose(-1, -2).unsqueeze(-1)
    Et = E.transpose(-2, -3)                                         # [.., i, j, K] = E[j, i]
    term = (aqkT * Q.unsqueeze(-3) + akkT * (bt * Kc).unsqueeze(-3)) * Et
    dkt = torch.where(upper, term, 0.0).sum(-2)
    dq2 = dq2_pre + chunks(dq)
    dk2 = dk2_pre * bt + chunks(dk) + dkt
    dg2 = Q * dq2_pre + (dk2_pre * bt - dkt) * Kc + chunks(dg)
    t = dk2_pre * Kc                                                 # [b, h, n, C, K]
    db = torch.stack([t[..., :64].sum(-1), t[..., 64:].sum(-1)], 0)  # [2, b, h, n, C]
    db2 = db.permute(0, 1, 3, 4, 2).reshape(2, q.shape[0], q.shape[1], q.shape[2])
    return unchunk(dq2), unchunk(dk2), db2, unchunk(dg2)

