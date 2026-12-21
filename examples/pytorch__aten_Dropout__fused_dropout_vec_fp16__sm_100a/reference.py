# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Dropout.cu#L45-L113
#   (fused_dropout_kernel_vec<Half, float, uint32, VEC 8, bool>; launcher L213-L260; dropout_cuda L325-L350)
# RNG: curand Philox4x32-10 as PyTorch uses it (curand_init(seed, subsequence = thread index, offset), curand_uniform4),
#   CUDA 13.2 (the toolkit the PTX was built with): include/curand_kernel.h L926-L958 (curand4), L971-L1043 (skipahead,
#   skipahead_sequence, curand_init), curand_philox4x32_x.h (round, Philox_State_Incr[_hi]), curand_uniform.h L74-L82, L273-L276.
"""F.dropout(x, p=0.1, training=True) on x fp16 [65536] (keep probability p_keep = float32(0.9)), fresh default generator
(seed 67280421310721, philox offset 0, not graph-captured).

Kernel mapping (grid 256 x block 256, VEC 8, ELEMS 8, one loop iteration per thread since 65536 < 256*256*8):
element i belongs to thread t = i // 8 and uses the (i % 8)-th uniform that thread draws.
curand_init(seed, t, offset): key = (seed lo, seed hi), counter = (offset/4 lo, offset/4 hi, t lo, t hi) (offset is a
multiple of 4: PyTorch advances the philox offset in multiples of 4). Draw d (0 or 1) returns Philox4x32-10 of the counter
with x += d; the uniform is u = float(c) * 2^-32 + 2^-33 (curand _curand_uniform4).
keep = u < p_keep; out = half(float(x) * float(keep) * scale), scale = 1.0 / p_keep (ideal real: x * keep / p_keep);
mask = keep, a bool stored as one byte 0/1 (returned here as uint8 0/1, the same bytes).

Integer Philox in int64 tensors: the high word of each 32x32-bit product from 16-bit halves (no int64 overflow), the low
word as (a * c) & 0xFFFFFFFF (exact also under 64-bit wraparound), tensor-tensor xor as
(a | b) - (a & b), as in the Triton seeded-dropout reference of this benchmark."""
import struct

import torch

M32 = 0xFFFFFFFF
M0, M1 = 0xD2511F53, 0xCD9E8D57          # PHILOX_M4x32_0, PHILOX_M4x32_1
W0, W1 = 0x9E3779B9, 0xBB67AE85          # PHILOX_W32_0, PHILOX_W32_1
INV_2POW32 = struct.unpack("<f", bytes.fromhex("0000802f"))[0]       # CURAND_2POW32_INV = 0f2F800000 = 2^-32
HALF_INV_2POW32 = struct.unpack("<f", bytes.fromhex("0000002f"))[0]  # CURAND_2POW32_INV / 2 = 0f2F000000 = 2^-33
VEC, THREADS = 8, 256 * 256


def _f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def _mulhilo(a, c):
    """(a * c) >> 32 and (a * c) & 0xFFFFFFFF for a 32-bit constant a and an int64 tensor c in [0, 2^32)."""
    hi, lo = c >> 16, c & 0xFFFF
    t = a * lo
    u = a * hi
    return (u + (t >> 16)) >> 16, (a * c) & M32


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


def reference(x, p, seed, offset, offset_intragraph, captured):
    assert captured == 0 and offset % 4 == 0  # PhiloxCudaState not graph-captured; offsets advance in multiples of 4
    n = x.shape[0]
    i = torch.arange(n, device=x.device, dtype=torch.int64)
    t = i // VEC                       # thread index = curand subsequence
    j = i % VEC                        # position in the thread's 8 uniforms
    base = offset // 4
    zero = i * 0
    c0 = (zero + (base & M32)) + j // 4   # counter.x: offset/4 + draw number (no carry: < 2^32 here)
    c1 = zero + ((base >> 32) & M32)
    c2 = t & M32                         # counter.z/w: subsequence (t < 2^32)
    c3 = zero
    r0, r1, r2, r3 = philox4x32_10(c0, c1, c2, c3, seed & M32, (seed >> 32) & M32)
    k = j % 4
    bits = torch.where(k == 0, r0, torch.where(k == 1, r1, torch.where(k == 2, r2, r3)))
    u = bits.to(torch.float32) * INV_2POW32 + HALF_INV_2POW32
    p32 = _f32(p)                        # the kernel's accscalar_t p (float)
    keep = u < p32
    out = (x.float() * keep.to(torch.float32) / p32).to(torch.float16)   # * scale, scale = 1.0 / p
    return out, keep.to(torch.uint8)
