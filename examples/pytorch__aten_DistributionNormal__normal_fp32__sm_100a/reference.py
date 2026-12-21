# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/DistributionTemplates.h#L49-L169
#   (distribution_elementwise_grid_stride_kernel<float, 4>, distribution_nullary_kernel) and L443-L472 (normal_and_transform,
#   normal_kernel: out = rand * std + mean, transformation::normal).
# RNG: curand Philox4x32-10 + Box-Muller as PyTorch uses it (curand_init(seed, subsequence = thread index, offset),
#   curand_normal4 -> curand4 + _curand_box_muller), CUDA 13.2 include/curand_kernel.h L926-L958 (curand4), L971-L1043
#   (skipahead, skipahead_sequence, curand_init), curand_philox4x32_x.h, curand_normal.h L70-L86 (_curand_box_muller, device
#   path: logf, __sincosf), L165-L178 (curand_box_muller4), L444-L447 (curand_normal4).
"""torch.empty(65536, device='cuda').normal_(0.0, 1.0), fp32, fresh default generator (seed 67280421310721, philox offset 0).

Kernel mapping (grid 256 x block 256 = 65536 threads, unroll 4): thread t draws one curand_normal4 and stores only its
first component to out[t] (the other three indices t + 65536*ii are >= numel).
curand_init(seed, t, offset): key = (seed lo, seed hi), counter = (offset/4 lo, offset/4 hi, t lo, t hi) (offset is a
multiple of 4: PyTorch advances the philox offset in multiples of 4). The first draw is Philox4x32-10 of that counter;
component x of curand_normal4 = _curand_box_muller(r0, r1).x:
  u = float(r0) * 2^-32 + 2^-33, v = float(r1) * (2^-32 * 2pi) + (2^-32 * 2pi) / 2 (curand's f32 constants),
  s = sqrt(-2 log u), x = sin(v) * s.   out = x * std + mean.

Integer Philox in int64 tensors: 32x32-bit products split into 16-bit halves (no int64 overflow), tensor-tensor xor as
(a | b) - (a & b), as in the Triton seeded-dropout reference of this benchmark."""
import struct

import torch

M32 = 0xFFFFFFFF
M0, M1 = 0xD2511F53, 0xCD9E8D57          # PHILOX_M4x32_0, PHILOX_M4x32_1
W0, W1 = 0x9E3779B9, 0xBB67AE85          # PHILOX_W32_0, PHILOX_W32_1


def _hexf(h):
    return struct.unpack(">f", bytes.fromhex(h))[0]


INV_2POW32 = _hexf("2F800000")           # CURAND_2POW32_INV
HALF_INV_2POW32 = _hexf("2F000000")      # CURAND_2POW32_INV / 2
INV_2POW32_2PI = _hexf("30C90FDB")       # CURAND_2POW32_INV_2PI
HALF_INV_2POW32_2PI = _hexf("30490FDB")  # CURAND_2POW32_INV_2PI / 2


def _mulhilo(a, c):
    """(a * c) >> 32 and (a * c) & 0xFFFFFFFF for a 32-bit constant a and an int64 tensor c in [0, 2^32)."""
    hi, lo = c >> 16, c & 0xFFFF
    t = a * lo
    u = a * hi
    return (u + (t >> 16)) >> 16, ((u & 0xFFFF) * 65536 + t) & M32


def _xor(a, b):
    return (a | b) - (a & b)


def philox4x32_10(c0, c1, c2, c3, k0, k1):
    """curand_Philox4x32_10: 10 rounds of {hi1^c1^k0, lo1, hi0^c3^k1, lo0}, key bumped between rounds."""
    for r in range(10):
        hi0, lo0 = _mulhilo(M0, c0)
        hi1, lo1 = _mulhilo(M1, c2)
        c0, c1, c2, c3 = _xor(hi1, c1) ^ k0, lo1, _xor(hi0, c3) ^ k1, lo0
        k0, k1 = (k0 + W0) & M32, (k1 + W1) & M32
    return c0, c1, c2, c3


def reference(numel, seed, offset, offset_intragraph, captured, mean, std):
    assert captured == 0 and offset % 4 == 0  # PhiloxCudaState not graph-captured; offsets advance in multiples of 4
    t = torch.arange(numel, dtype=torch.int64)   # thread index = curand subsequence = output index
    base = offset // 4
    zero = t * 0
    c0 = zero + (base & M32)
    c1 = zero + ((base >> 32) & M32)
    c2 = t & M32
    c3 = zero
    r0, r1, _, _ = philox4x32_10(c0, c1, c2, c3, seed & M32, (seed >> 32) & M32)
    u = r0.to(torch.float32) * INV_2POW32 + HALF_INV_2POW32
    v = r1.to(torch.float32) * INV_2POW32_2PI + HALF_INV_2POW32_2PI
    s = torch.sqrt(-2.0 * torch.log(u))
    return torch.sin(v) * s * std + mean
