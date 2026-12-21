# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/gdn/example_wy_fast_bwd_split.py#L251-L410 (tilelang_wy_fast_bwd_split kernel body; the second half
# of fla bwd_prepare_wy_repr, examples/gdn/example_wy_fast_bwd_split.py#L1-L17, compared in run_test L413-L508).
# Config of the compiled PTX: B=1, S=512, H=8, DK=128, chunk 64, block_DK 32, bf16 inputs, f32 accum and gates
# (main() L511-L530 with S=512). Per 64-token chunk c of (b, h), rows i, columns j:
#   L   = strict-lower(dA);  X = bf16(L @ A^T);  Y = A^T @ X                         (L341-L354, bf16 dA_shared copies)
#   D   = where(i > j and G_i - G_j <= 0, -Y * exp(G_i - G_j), 0)  (f32), Db = bf16(D)  (L355-L368)
#   Kb  = bf16(K * beta);  Aacc = Kb @ K^T;  P = Db @ K;  Q = Db^T @ Kb                 (L374-L386)
#   dk  = bf16(dk_in + Q + bf16(P * beta));  dbeta_k = bf16(sum_k P * K)              (L387-L393, L407-L408)
#   dg_A_positive[c*64+i, j] = D[i, j] * Aacc[i, j];  dg_A_negative[c*64+j, i] = D[i, j] * Aacc[i, j]   (L395-L405)
import torch

C = 64


def chunks(x):
    """[B, S, H, D] -> [B, NT, H, C, D] (f32)"""
    b, s, h, d = x.shape
    return x.float().reshape(b, s // C, C, h, d).permute(0, 1, 3, 2, 4)


def unchunk(x):
    """[B, NT, H, C, D] -> [B, S, H, D]"""
    b, n, h, c, d = x.shape
    return x.permute(0, 1, 3, 2, 4).reshape(b, n * c, h, d)


def reference(A, Beta, G, K, dA, dk):
    b, s, h, _ = K.shape
    n = s // C
    a, k, da, dk0 = chunks(A), chunks(K), chunks(dA), chunks(dk)
    beta = Beta.float().reshape(b, n, C, h).permute(0, 1, 3, 2).unsqueeze(-1)      # [b, n, h, i, 1]
    g = G.reshape(b, n, C, h).permute(0, 1, 3, 2)                                  # [b, n, h, i]
    ii = torch.arange(C, device=K.device).reshape(C, 1)
    jj = torch.arange(C, device=K.device).reshape(1, C)
    low = ii > jj
    l = torch.where(low, da, 0.0)
    x = (l @ a.transpose(-1, -2)).to(torch.bfloat16).float()
    y = a.transpose(-1, -2) @ x
    gd = g.unsqueeze(-1) - g.unsqueeze(-2)
    d = torch.where(low & (gd <= 0), -y * torch.exp(gd), 0.0)
    db = d.to(torch.bfloat16).float()
    kb = (k * beta).to(torch.bfloat16).float()
    aacc = kb @ k.transpose(-1, -2)
    p = db @ k
    q = db.transpose(-1, -2) @ kb
    dk_new = dk0 + q + (p * beta).to(torch.bfloat16).float()
    dbeta = (p * k).sum(-1)                                                        # [b, n, h, i]
    daa = d * aacc
    dk_out = unchunk(dk_new).to(torch.bfloat16)
    dbeta_out = dbeta.permute(0, 1, 3, 2).reshape(b, s, h).to(torch.bfloat16)
    pos = unchunk(daa)
    neg = unchunk(daa.transpose(-1, -2))
    return dk_out, dbeta_out, pos, neg
