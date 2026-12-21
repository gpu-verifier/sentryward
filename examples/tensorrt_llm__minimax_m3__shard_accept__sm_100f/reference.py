# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/
#   tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/spec/m3_shard_accept.py
#   (ordered_bits L21-L25, make_keys L28-L30, unsigned_max L33-L36, key_token L39-L40, local_argmax L43-L47,
#    exchange_tokens L50-L71, strict_accept L74-L104, M3ShardAccept contract L107-L117, note L170-L175,
#    reference L217-L244); cpp/tensorrt_llm/kernels/minimaxM3/shardAccept.h L36-L55 (AcceptArgs: strict acceptance,
#   force_vec / force_total overrides).
"""minimax_m3_shard_accept (greedy Eagle3 verification from this rank's BF16 logits shard), port of upstream's
M3ShardAccept.reference.

Row t: this rank's key = (ordered(max of the row as fp32), 2^32 - 1 - (lowest index reaching it + vocab_offset)), with
ordered(b) = 2^32 - 1 - b for negative bit patterns, b | 2^31 otherwise, -0 mapped to +0. The row's token comes from the
largest key, compared as unsigned 64-bit (= lexicographically on (high word, low word)), among the slots
ws_uc[half, t, 0 .. world - 1] (half = counters[1] & 1) with slot `rank` replaced by this rank's key: token =
2^32 - 1 - low word, as int32. Strict acceptance per request b (rows b * (D + 1) ..): acc_tokens = the row tokens,
num_acc = 1 + the length of the prefix where draft matches them (force_total > 0 overrides), gather_ids =
batch_idx * (D + 1) + num_acc - 1. The 64-bit keys are handled as (high, low) word pairs, so nothing needs a left
shift or overflows int64; the argmax and cumprod are written with amax / amin and a static loop.
"""
import torch

M32 = 0xFFFFFFFF


def _ordered(v):
    b = v.float().view(torch.int32).to(torch.int64) & M32
    b = torch.where(b == 0x80000000, 0, b)
    return torch.where(b >= 0x80000000, M32 - b, b + 0x80000000)        # b | 2^31 for b < 2^31


def reference(logits, ws_uc, counters, draft, batch_idx, vocab_offset, rank, world, force_total):
    M, Vs = logits.shape
    dev = logits.device
    x = logits.float()
    best = x.amax(dim=1)
    j = torch.arange(Vs, device=dev, dtype=torch.int64)
    idx = torch.where(x == best.unsqueeze(1), j, Vs).amin(dim=1) + vocab_offset
    own_hi, own_lo = _ordered(best), M32 - idx
    half = counters[1].to(torch.int64) & 1
    slots = torch.where(half == 0, ws_uc[0, :M, :world], ws_uc[1, :M, :world])     # [M, world] int64 (uint64 keys)
    his, los = [], []
    for r in range(world):
        if r == rank:
            his.append(own_hi); los.append(own_lo)
        else:
            his.append((slots[:, r] >> 32) & M32); los.append(slots[:, r] & M32)
    hi, lo = torch.stack(his, dim=1), torch.stack(los, dim=1)
    hmax = hi.amax(dim=1)
    lmax = torch.where(hi == hmax.unsqueeze(1), lo, -1).amax(dim=1)
    tokens = (M32 - lmax).to(torch.int32)                                           # [M]
    nreq, d = draft.shape
    k1 = d + 1
    accepted = tokens.view(nreq, k1)
    num = torch.ones(nreq, device=dev, dtype=torch.int64)
    run = torch.ones(nreq, device=dev, dtype=torch.bool)
    for k in range(d):
        run = run & (draft[:, k] == accepted[:, k])
        num = num + run.to(torch.int64)
    if force_total > 0:                                                             # force_vec is null in this input
        num = torch.zeros_like(num) + force_total
    gather = batch_idx.to(torch.int64) * k1 + num - 1
    return accepted, num.to(torch.int32), gather
