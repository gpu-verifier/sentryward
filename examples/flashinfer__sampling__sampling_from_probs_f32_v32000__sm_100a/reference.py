# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/sampling.cuh
# (SamplingFromProbKernel L794-L859: curand_init(seed, bx, offset) L808, u = curand_uniform L824, inverse-CDF search over
#  the positive probabilities DeviceSamplingFromProb L585-L657, fallback to the last positive index / valid = false
#  L841-L858); flashinfer/sampling.py L320-L355 (sampling_from_probs returns samples and, with return_valid, valid).
# RNG: cuRAND (CUDA 13.2) curand_kernel.h curand_init L1022-L1037, skipahead L971, skipahead_sequence L995, curand L888;
#      curand_philox4x32_x.h _philox4x32round / curand_Philox4x32_10 L160-L195; curand_uniform.h _curand_uniform L69-L72.
"""flashinfer.sampling.sampling_from_probs (deterministic, no indices, scalar seed/offset).

Row b draws u_b = curand_uniform of the Philox4x32-10 stream curand_init(seed, subsequence = b, offset): key = (seed lo,
seed hi), counter = (offset / 4 lo, offset / 4 hi, b lo, b hi), word offset % 4 of the first block; u = x * 2^-32 + 2^-33.
With q = p where p > 0 else 0 and cdf_j = sum_{i <= j} q_i (exact), the sample is the first j with p_j > 0 and
cdf_j > u_b; when there is none (the row's positive mass is <= u_b) it is the last j with p_j > 0 and, if the row has no
positive entry, 0 with valid = false. Philox is written with 64-bit integer ops that never overflow (16-bit limbs for the
32 x 32 -> 64 products); the prefix sum is exact (blocked sums), independent of the kernel's 4096-wide tiles and scan.
"""
import torch

M32 = 0xFFFFFFFF
W0, W1 = 0x9E3779B9, 0xBB67AE85      # PHILOX_W32_0/1
K0, K1 = 0xD2511F53, 0xCD9E8D57      # PHILOX_M4x32_0/1


def _mulhilo(a, b):
    """(hi, lo) of the 64-bit product of the constant a < 2^32 and the int64 tensor b in [0, 2^32)."""
    bl, bh = b & 0xFFFF, b >> 16
    pl = bl * a
    t = bh * a + (pl >> 16)
    return t >> 16, (t & 0xFFFF) * 65536 + (pl & 0xFFFF)


def _xor(a, b):
    """a ^ b; for two tensors as (a | b) - (a & b)."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return (a | b) - (a & b)
    return a ^ b


def _philox(c0, c1, c2, c3, k0, k1):
    for _ in range(10):
        hi0, lo0 = _mulhilo(K0, c0)
        hi1, lo1 = _mulhilo(K1, c2)
        c0, c1, c2, c3 = _xor(_xor(hi1, c1), k0), lo1, _xor(_xor(hi0, c3), k1), lo0
        k0, k1 = (k0 + W0) & M32, (k1 + W1) & M32
    return c0, c1, c2, c3


def _curand_first(seed, subsequence, offset):
    """First curand() after curand_init(seed, subsequence, offset); subsequence is an int64 tensor in [0, 2^63)."""
    z = subsequence & M32
    w = (subsequence >> 32) & M32
    n = offset // 4
    c0 = torch.zeros_like(z) + (n & M32)
    c1 = torch.zeros_like(z) + ((n >> 32) & M32)
    out = _philox(c0, c1, z, w, seed & M32, (seed >> 32) & M32)
    return out[offset & 3]


def _uniform(x):
    return x.to(torch.float32) * (2.0 ** -32) + (2.0 ** -33)


def _cumsum(q, block=128):
    """Inclusive prefix sum along dim 1 (exact; two-level blocked sum)."""
    B, V = q.shape
    nb = V // block
    assert nb * block == V
    x = q.reshape(B, nb, block)
    i = torch.arange(block, device=q.device)
    within = torch.where(i.view(block, 1) <= i.view(1, block), x.unsqueeze(3), 0.0).sum(dim=2)
    c = torch.arange(nb, device=q.device)
    before = torch.where(c.view(nb, 1) < c.view(1, nb), x.sum(dim=2).unsqueeze(2), 0.0).sum(dim=1)
    return (within + before.unsqueeze(2)).reshape(B, V)


def reference(probs, seed, offset):
    B, V = probs.shape
    row = torch.arange(B, device=probs.device, dtype=torch.int64)
    u = _uniform(_curand_first(seed, row, offset))                       # [B]
    pos = probs > 0
    cdf = _cumsum(torch.where(pos, probs, 0.0))
    j = torch.arange(V, device=probs.device, dtype=torch.int64)
    first = torch.where(pos & (cdf > u.unsqueeze(1)), j, V).amin(dim=1)
    last = torch.where(pos, j, -1).amax(dim=1)
    found = first < V
    sample = torch.where(found, first, torch.where(last >= 0, last, 0))
    valid = found | (last >= 0)
    return sample.to(torch.int32), valid
