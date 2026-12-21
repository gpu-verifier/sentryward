# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/prepare_scheduler.py
"""FlashPrepareScheduler for varlen q/k (packgqa, qhead_per_khead 4, nheads_computed 8, zfill_padded_output, ctas_per_sm 1,
no min_blocks_floor, max_kvblocks_in_l2 128), one warp, batch 8.

num_m_blocks[b] = (4 * seqlen_q + 127) // tile_m_divmod(128), num_n_blocks[b] = (seqlen_k + 127) // tile_n_divmod(128)
(FastDivmod: unsigned 32-bit quotient); total = sum_b num_m * num_n;
blocks_per_sm = max(int(total * sm_margin * 8 / num_sm), 1), sm_margin = max(num_sm / 128 + 0.001, 1.1);
splits = max(min(ceil_div(num_n, blocks_per_sm), num_splits_static), 1); num_n' = ceil_div(num_n, splits);
nheads_in_l2 = min(16/8/4/2/1 by num_n' * k <= 128, 8). tile_count_semaphore[0] = 0.
ceil_div is CuTe's: truncating quotient plus one for a nonnegative inexact quotient (b >= 1 here).
Truncating division is written with floor_divide plus a correction for negative inexact quotients.
"""
import torch


def _udiv128(x):
    x64 = x.to(torch.int64)
    x64 = torch.where(x64 < 0, x64 + 4294967296, x64)
    return torch.bitwise_right_shift(x64, 7).to(torch.int32)


def _ceil_div(a, b):
    f = torch.floor_divide(a, b)
    q = torch.where((a < 0) & (a != f * b), f + 1, f)
    return torch.where((a >= 0) & (a != q * b), q + 1, q)


def reference(cu_seqlens_q, cu_seqlens_k, num_sm, num_splits_static):
    sq = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    sk = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
    num_m = _udiv128(sq * 4 + 127)
    num_n = _udiv128(sk + 127)
    total = (num_m * num_n).sum().to(torch.int32)
    margin = max(float(num_sm) / 128.0 + 0.001, 1.1)
    bps = torch.clamp((total.to(torch.float32) * margin * 8.0 / float(num_sm)).to(torch.int32), min=1)
    splits = torch.clamp(torch.clamp(_ceil_div(num_n, bps), max=int(num_splits_static)), min=1)
    n2 = _ceil_div(num_n, splits)
    l2 = torch.where(n2 * 2 <= 128, 2, 1)
    l2 = torch.where(n2 * 4 <= 128, 4, l2)
    l2 = torch.where((n2 * 16 <= 128) | (n2 * 8 <= 128), 8, l2)
    sem = torch.zeros_like(cu_seqlens_q[:1])
    return sem, num_m, splits.to(torch.int32), l2.to(torch.int32)
