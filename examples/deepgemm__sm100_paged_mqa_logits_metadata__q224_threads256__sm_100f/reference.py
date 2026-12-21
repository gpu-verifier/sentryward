# Source: deepseek-ai/DeepGEMM @ 5081f8513af57e61696de4f4f04b0e707ffb503e
#  deep_gemm/include/deep_gemm/scheduler/sm100_paged_mqa_logits.cuh L29-L39 (a request = a run of consecutive equal
#  `indices`; its context length is context_lens at the run's last token), L49-L158 (sm100_paged_mqa_logits_metadata:
#  request cost = ceil(context_len / SPLIT_KV) * (2 * BLOCK_Q * ceil(n / BLOCK_Q) + n) L109-L123, inclusive request
#  cost prefix, boundary i in 0..num_sms at target i * (total / num_sms) + min(i, total % num_sms), request = upper
#  bound (first prefix > target, sm100_mqa_logits.cuh L81-L93), schedule_meta[i] = (request's first token,
#  (target - cost_before) / split_cost), tail sentinel (num_q_tokens_total, 0)).
#  Constants: csrc/jit_kernels/impls/sm100_mqa_logits.hpp L11-L16, L26-L61 (<SPLIT_KV 384, num_sms 148 (PTX
#  instantiation), block_q 4, 256 threads>); host csrc/apis/attention.hpp L136-L171 (schedule_meta [num_sms + 1, 2]).
# Requests are handled at token granularity (a token starts a request iff it is token 0 or its index differs from the
# previous token's); prefix sums / upper bound / the r-th request start are written with pairwise masks. The token-cost
# fallback (L114-L141, taken only on uint32 overflow of the cost prefix) is not written: with context_lens <= 65536 and
# 224 tokens the total cost is at most 171 * (8 * (56 + 224) + 224) < 2^32 (input bounds), so it is unreachable.
import torch

SPLIT_KV, NUM_SMS, BLOCK_Q = 384, 148, 4


def reference(context_lens, indices):
    N = indices.shape[0]
    dev = indices.device
    k = torch.arange(N, device=dev)
    ind = indices.to(torch.int64)
    prev = torch.cat([ind[:1], ind[:-1]])
    start = (k == 0) | (ind != prev)                                                     # [N] request starts
    le = k.view(1, N) <= k.view(N, 1)                                                    # [k, j]: j <= k
    rank = torch.where(le & start.view(1, N), 1, 0).sum(dim=1) - 1                       # request index of start tokens
    nxt = torch.where(start.view(1, N) & (k.view(1, N) > k.view(N, 1)), k.view(1, N), N).amin(dim=1)   # next start
    n = nxt - k                                                                          # tokens of the request at k
    ctx = context_lens.reshape(-1).to(torch.int64)[torch.clamp(nxt - 1, min=0)]
    split_cost = 2 * BLOCK_Q * torch.floor_divide(n + BLOCK_Q - 1, BLOCK_Q) + n
    cost = torch.where(start, torch.floor_divide(ctx + SPLIT_KV - 1, SPLIT_KV) * split_cost, 0)
    prefix = torch.where(le, cost.view(1, N), 0).sum(dim=1)                              # inclusive, per token
    total = prefix[N - 1]
    num_requests = torch.where(start, 1, 0).sum()
    cps = torch.floor_divide(total, NUM_SMS)
    rem = total - cps * NUM_SMS
    b = torch.arange(NUM_SMS + 1, device=dev)
    target = b * cps + torch.minimum(b, rem)                                             # [149]
    req = torch.where(start.view(1, N) & (prefix.view(1, N) <= target.view(-1, 1)), 1, 0).sum(dim=1)   # upper bound
    sel = start.view(1, N) & (rank.view(1, N) == req.view(-1, 1))                        # [149, N] the request's start
    q_tok = torch.where(sel, k.view(1, N), 0).sum(dim=1)
    before = torch.where(sel, (prefix - cost).view(1, N), 0).sum(dim=1)
    sc = torch.where(sel, split_cost.view(1, N), 0).sum(dim=1)
    live = req < num_requests
    q_tok = torch.where(live, q_tok, N)
    kv_split = torch.where(live, torch.floor_divide(target - before, torch.where(live, sc, 1)), 0)
    return torch.stack([q_tok, kv_split], dim=1).to(torch.int32)                         # [num_sms + 1, 2]
