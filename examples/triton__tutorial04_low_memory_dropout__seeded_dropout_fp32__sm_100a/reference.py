# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/04-low-memory-dropout.py
# Philox: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/triton/language/random.py
"""Triton tutorial 04 _seeded_dropout: keep[i] = tl.rand(seed, i) > p, output = where(keep, x / (1 - p), 0).

tl.rand(seed, i) = uint_to_uniform_float(c0 of Philox4x32 with 10 rounds, counter (i, 0, 0, 0), key (seed_lo, seed_hi)):
bitcast to int32, negative values -> ~x, then float32(x) * 4.6566127342e-10 (f32). The mask depends only on the seed
and the element index; the 32x32-bit products are split into 16-bit halves so that int64 tensors do not overflow.
"""
import torch

M32 = 0xFFFFFFFF


def _mulhilo(a, c):
    """(a * c) >> 32 and (a * c) & 0xFFFFFFFF for a 32-bit constant a and int64 tensor c in [0, 2^32), without int64 overflow."""
    hi, lo = c >> 16, c & 0xFFFF
    t = a * lo
    u = a * hi
    return (u + (t >> 16)) >> 16, ((u & 0xFFFF) * 65536 + t) & M32


def _xor(a, b):
    """a ^ b for nonnegative int64 tensors (tensor-tensor xor written as (a | b) - (a & b))."""
    return (a | b) - (a & b)


def reference(x, p, seed):
    n = x.shape[0]
    c0 = torch.arange(n, device=x.device, dtype=torch.int64)
    c1 = c0 * 0
    c2 = c0 * 0
    c3 = c0 * 0
    k0, k1 = seed & M32, (seed >> 32) & M32
    A, B = 0xD2511F53, 0xCD9E8D57
    for _ in range(10):
        hb, lb = _mulhilo(B, c2)
        ha, la = _mulhilo(A, c0)
        c0, c2, c1, c3 = _xor(hb, c1) ^ k0, _xor(ha, c3) ^ k1, lb, la
        k0 = (k0 + 0x9E3779B9) & M32
        k1 = (k1 + 0xBB67AE85) & M32
    s = torch.where(c0 >= 2 ** 31, c0 - 2 ** 32, c0)          # bitcast to int32
    s = torch.where(s < 0, -s - 1, s)                         # ~x for negative x
    u = s.to(torch.float32) * 4.6566127342e-10                 # f32 multiply by the f32 scale
    keep = u > p
    return torch.where(keep, x / (1 - p), torch.zeros_like(x))
