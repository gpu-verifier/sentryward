# Source: deepseek-ai/DeepGEMM @ 5081f8513af57e61696de4f4f04b0e707ffb503e
#  deep_gemm/include/deep_gemm/scheduler/sm100_mqa_logits.cuh: metadata layout L31-L34 (per-SM start pairs, per-SM
#  split counts, then one KV span per Q block from word align(3 * num_sms, 2)), KV span L20-L54 (min clamped k_start /
#  max clamped k_end over the Q block's rows, base rounded down to 4, ceil((end - base) / SPLIT_KV) splits), cost L127
#  (kSplitCost * splits + kSegmentCost for a non-empty block), balancing L135-L161 (boundary i at cost target
#  i * (total / num_sms) + min(i, total % num_sms); upper bound = first inclusive cost prefix > target (L81-L93);
#  split offset = min((max(target - cost_before, segment) - segment) / split_cost, splits - 1); tail sentinel
#  (num_q_blocks, 0) at target == total; SM count = work between consecutive boundaries).
#  Template constants: csrc/jit_kernels/impls/sm100_mqa_logits.hpp L11-L16 (split cost 2, segment cost 3,
#  SPLIT_KV 384), L71-L115 (launch <block_q = 128 / num_heads = 4, 384, num_sms = 148 (PTX instantiation), 3, 2, 256>).
# Integer arithmetic in int64. Prefix sums and the upper bound are written with pairwise masks; under upstream's contract (k_start <= k_end per row; host bound L81-L84) no
# uint32 wrap occurs and the prefixes are nondecreasing, so upper_bound = count of prefixes <= target.
import torch

BLOCK_Q, SPLIT_KV, NUM_SMS, SEG_COST, SPLIT_COST = 4, 384, 148, 3, 2


def _incl_prefix(x):
    n = x.shape[0]
    i = torch.arange(n, device=x.device)
    return torch.where(i.view(1, n) <= i.view(n, 1), x.view(1, n), 0).sum(dim=1)


def reference(ks, ke, num_kv_tokens):
    nq = ks.shape[0]
    nb = (nq + BLOCK_Q - 1) // BLOCK_Q
    dev = ks.device
    rows = torch.clamp(torch.arange(nb, device=dev).view(nb, 1) * BLOCK_Q + torch.arange(BLOCK_Q, device=dev).view(1, BLOCK_Q),
                       max=nq - 1)                                                       # [nb, 4]
    k_start = torch.clamp(ks.to(torch.int64)[rows], max=num_kv_tokens)
    k_end = torch.clamp(ke.to(torch.int64)[rows], max=num_kv_tokens)
    base = torch.floor_divide(k_start.amin(dim=1), 4) * 4                                # [nb]
    splits = torch.floor_divide(k_end.amax(dim=1) - base + (SPLIT_KV - 1), SPLIT_KV)     # [nb]
    cost = SPLIT_COST * splits + torch.where(splits == 0, 0, SEG_COST)
    work_prefix = _incl_prefix(splits)
    cost_prefix = _incl_prefix(cost)
    total_work = work_prefix[nb - 1]
    total_cost = cost_prefix[nb - 1]
    cps = torch.floor_divide(total_cost, NUM_SMS)
    rem = total_cost - cps * NUM_SMS
    b = torch.arange(NUM_SMS + 1, device=dev)                                            # boundaries 0 .. num_sms
    target = b * cps + torch.minimum(b, rem)
    q = torch.where(cost_prefix.view(1, nb) <= target.view(-1, 1), 1, 0).sum(dim=1)      # upper bound
    qc = torch.clamp(q, max=nb - 1)
    qp = torch.clamp(q - 1, min=0)
    cost_before = torch.where(q == 0, 0, cost_prefix[qp])
    work_before = torch.where(q == 0, 0, work_prefix[qp])
    split_off = torch.minimum(torch.floor_divide(torch.clamp(target - cost_before, min=SEG_COST) - SEG_COST, SPLIT_COST),
                              splits[qc] - 1)
    tail = target == total_cost
    start_q = torch.where(tail, nb, q)
    start_split = torch.where(tail, 0, split_off)
    work_off = torch.where(tail, total_work, work_before + split_off)
    starts = torch.stack([start_q[:NUM_SMS], start_split[:NUM_SMS]], dim=1).reshape(2 * NUM_SMS)
    counts = work_off[1:] - work_off[:NUM_SMS]
    pad = (3 * NUM_SMS + 1) // 2 * 2 - 3 * NUM_SMS                                       # 0 for 148 SMs
    spans = torch.stack([base, splits], dim=1).reshape(2 * nb)
    parts = [starts, counts] + ([torch.zeros_like(counts[:pad])] if pad else []) + [spans]
    return torch.cat(parts).to(torch.int32)
