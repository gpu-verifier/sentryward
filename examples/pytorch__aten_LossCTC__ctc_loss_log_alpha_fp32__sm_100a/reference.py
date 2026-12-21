# Source: pytorch/pytorch @ 43c65fea9019d7722a5cbb4ef70313279bba9af2
#  Upstream reference: torch/testing/_internal/common_nn.py L3013-L3047 (ctcloss_reference: augmented targets
#  l' = blank l_0 blank ... l_{L-1} blank, alpha_0 = (p[0, blank], p[0, l_0], 0, ...), alpha_t = p[t, l'] *
#  (alpha_{t-1}[s] + alpha_{t-1}[s-1] + [l'_{s-2} != l'_s] alpha_{t-1}[s-2]), loss = -log(alpha_{T-1}[-2:].sum())).
#  The CUDA op returns the same recursion in log space: log_alpha[b, t, s] = log(alpha_t[s]) and
#  neg_log_likelihood[b] = the per-sequence loss (aten/src/ATen/native/cuda/LossCTC.cu L64-L72, kernel L73-L207).
#  log(a + b + c) is written as torch.logsumexp defines it (aten/src/ATen/native/ReduceOps.cpp L1575-L1579:
#  m = amax, m := 0 where |m| = inf, log(sum(exp(x - m))) + m), with exp/log/maximum; zero terms are -inf.
#  Targets are read as upstream's host lays them out: sequence b at tg_batch_offsets[b] of the flat targets
#  (LossCTC.cu L240-L266; 2-D targets give b * targets.stride(0)), stride 1.
import torch


def _lse(terms):
    m = terms[0]
    for x in terms[1:]:
        m = torch.maximum(m, x)
    m = torch.where(m.abs() == float("inf"), 0.0, m)
    acc = torch.exp(terms[0] - m)
    for x in terms[1:]:
        acc = acc + torch.exp(x - m)
    return torch.log(acc) + m


def reference(log_probs, targets, tg_batch_offsets, blank):
    # The target position s is unrolled in Python (one [B] tensor per s): shifts s-1 / s-2 are then static list
    # indices, not symbolic coordinate arithmetic.
    T, B, K = log_probs.shape
    L = targets.shape[1]
    S = 2 * L + 1
    flat = targets.reshape(-1)
    labels = flat[tg_batch_offsets.view(B, 1) + torch.arange(L, device=targets.device).view(1, L)]   # [B, L]
    blanks = torch.zeros_like(labels[:, 0]) + blank                                                  # [B]
    lprime = [blanks if s % 2 == 0 else labels[:, s // 2] for s in range(S)]                         # l'_s, [B] each
    # [l'_{s-2} != l'_s]: false for every even s (both blank), so only odd s >= 3 carry the third term
    three = {s: lprime[s - 2] != lprime[s] for s in range(3, S, 2)}
    lp = log_probs.permute(1, 0, 2)                                                                 # [B, T, K]
    lps = [torch.gather(lp, 2, lprime[s].view(B, 1, 1).expand(B, T, 1)).squeeze(2) for s in range(S)]   # [B, T]
    neginf = torch.zeros_like(log_probs[0, :, 0]) - float("inf")                                    # [B]
    la = [lps[0][:, 0], lps[1][:, 0]] + [neginf] * (S - 2)
    rows = [torch.stack(la, dim=1)]
    for t in range(1, T):
        nxt = []
        for s in range(S):
            terms = [la[s]]
            if s >= 1:
                terms.append(la[s - 1])
            if s in three:
                terms.append(torch.where(three[s], la[s - 2], neginf))
            nxt.append(_lse(terms) + lps[s][:, t])
        la = nxt
        rows.append(torch.stack(la, dim=1))
    log_alpha = torch.stack(rows, dim=1)                                                            # [B, T, S]
    nll = -_lse([la[S - 1], la[S - 2]])
    return log_alpha, nll
