# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/rand/rand_uint.py (tilelang_rand_1d(M=1024, seed=42); the example checks it equals Triton's
# tl.randint4x(seed, offset), i.e. Philox4x32-10 with key (seed_lo, seed_hi) and counter (offset, 0, 0, 0)).
"""A[4 * c + j] = word j of Philox4x32-10(key = (42, 0), counter = (c, 0, 0, 0)), c = 0 .. 255."""
import torch

MASK = 0xFFFFFFFF


def _mulhilo(a, b):
    # a: Python int constant, b: int64 tensor of 32-bit values
    al, ah = a & 0xFFFF, a >> 16
    bl, bh = b & 0xFFFF, b >> 16
    ll = al * bl
    mid = ah * bl + al * bh
    lo_full = ll + (mid & 0xFFFF) * 65536
    lo = lo_full & MASK
    hi = (ah * bh + (mid >> 16) + (lo_full >> 32)) & MASK
    return hi, lo


def _xor(a, b):
    # tensor-tensor xor written with and/or: a ^ b = (a | b) - (a & b)
    return (a | b) - (a & b)


def reference():
    n = 256
    c0 = torch.arange(n, dtype=torch.int64)
    c1 = torch.zeros(n, dtype=torch.int64)
    c2 = torch.zeros(n, dtype=torch.int64)
    c3 = torch.zeros(n, dtype=torch.int64)
    k0, k1 = 42, 0
    for _ in range(10):
        hi_b, lo_b = _mulhilo(0xCD9E8D57, c2)
        hi_a, lo_a = _mulhilo(0xD2511F53, c0)
        c0, c1, c2, c3 = _xor(hi_b, c1) ^ k0, lo_b, _xor(hi_a, c3) ^ k1, lo_a
        k0 = (k0 + 0x9E3779B9) & MASK
        k1 = (k1 + 0xBB67AE85) & MASK
    out = torch.stack([c0, c1, c2, c3], dim=1).reshape(4 * n)
    # return the same 32-bit patterns as int32 (two's complement)
    return torch.where(out >= 0x80000000, out - 0x100000000, out).to(torch.int32)
