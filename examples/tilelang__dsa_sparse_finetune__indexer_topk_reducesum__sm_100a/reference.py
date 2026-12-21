# Source (pinned tile-ai/tilelang 439e5cec1a676adf8acbb2dfe91bd2d69a4119a7):
#   examples/dsa_sparse_finetune/indexer_topk_reducesum.py L208-L229 (ref_index_score: upstream reference),
#   L232-L265 (test_kernel: B 1, offsets [0, S], H 64, D 128, topk 64; test shape S = 128), L191-L205 (interface:
#   returns (topk_indices int32, topk_score f32)), L180-L186 (kernel: slots whose index exceeds the token position are
#   written as -1), index.py L69-L82 (prepare_token_indices: TokenIndices[t] = (0, t) for one sequence).
"""Lightning-indexer top-k + softmax (DSA sparse finetune), one sequence of S tokens (offsets [0, S]):
    logits[t, j] = sum_h relu(q[t, h] . k[j]) * w[t, h] * D**-0.5,   causal: only j <= t
    topk_logits, topk_indices = torch.topk(logits, k=64)              (sorted: descending)
    topk_score = softmax(topk_logits)                                  (f32)
Slots beyond the t + 1 causal keys of token t (t < 63) hold -inf logits in the upstream reference (score 0; their
index is an arbitrary masked position that the test excludes, `mask = ref score > 0`); the kernel writes index -1
there (L180-L183). The reference writes -1 and score 0 for those slots.
Order: descending logit (torch.topk sorted). Ties between equal finite logits: unspecified upstream (torch.topk; the
test compares index sets), resolved lowest index first. Written with pairwise ranks over the valid keys; softmax as exp(x - max) / sum.
"""
import torch


def reference(IndexQ, Weights, IndexK):
    S, H, D = IndexQ.shape
    TOPK = 64
    scale = D ** -0.5
    q = IndexQ.float()
    k = IndexK.float()
    w = Weights.float()
    qk = torch.einsum("thd,jd->thj", q, k)                                     # [S, H, S]
    logits = (torch.relu(qk) * w.unsqueeze(-1)).sum(dim=1) * scale             # [S, S]
    pos = torch.arange(S, device=q.device)
    valid = pos.reshape(1, S) <= pos.reshape(S, 1)                             # [t, j]: j <= t
    a = logits.unsqueeze(-1)                                                   # v_i [t, i, 1]
    b = logits.unsqueeze(-2)                                                   # v_j [t, 1, j]
    earlier = (pos.reshape(1, S) < pos.reshape(S, 1)).unsqueeze(0)             # [1, i, j]: j < i
    before = valid.unsqueeze(1) & ((b > a) | ((b == a) & earlier))             # valid j ranked before i
    rank = before.to(torch.int32).sum(dim=-1)                                  # [t, i]
    slot = torch.arange(TOPK, device=q.device)
    sel = valid.unsqueeze(1) & (rank.unsqueeze(1) == slot.to(torch.int32).reshape(1, TOPK, 1))   # [t, p, i]
    filled = slot.reshape(1, TOPK) <= pos.reshape(S, 1)                        # slot p holds a key iff p <= t
    idx = torch.where(sel, pos.to(torch.int32).reshape(1, 1, S), torch.zeros_like(pos.to(torch.int32)).reshape(1, 1, S)).sum(dim=-1)
    topk_indices = torch.where(filled, idx, torch.full_like(idx, -1))
    val = torch.where(sel, logits.unsqueeze(1), torch.zeros_like(logits.unsqueeze(1))).sum(dim=-1)    # [S, TOPK]
    vmax = val[:, 0:1]                                                         # rank 0 = row maximum
    e = torch.where(filled, torch.exp(val - vmax), torch.zeros_like(val))
    topk_score = e / e.sum(dim=-1, keepdim=True)
    return topk_indices.to(torch.int32), topk_score.to(torch.float32)
