# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/MultinomialKernel.cu
# (binarySearchForMultinomial L87-L120, sampleMultinomialWithReplacement L122-L174: curand_init(seed, idx, offset) with
#  idx = blockIdx.y * gridDim.x * blockDim.x + blockIdx.x * blockDim.x + threadIdx.x L138-L145, r = curand_uniform4().x
#  L160; launcher multinomial_with_replacement_kernel_impl L176-L247: normDist = renormRows(probs) L206, prefixSum =
#  cumsum(normDist, 1) L209, block 128 L216, grid ((n_sample - 1) / 128 + 1, min(numDist, maxGridY)) L220-L221,
#  generator offset increment L229-L230); aten/src/ATen/cuda/detail/UnpackRaw.cuh unpack L16-L25 (not captured: seed_.val,
#  offset_.val).
# RNG: cuRAND (CUDA 13.2) curand_kernel.h curand_init L1022-L1037, skipahead L971, skipahead_sequence L995, curand4 L926;
#      curand_philox4x32_x.h curand_Philox4x32_10 L160-L195; curand_uniform.h _curand_uniform4 L74-L82.
"""torch.multinomial(probs, n_sample, replacement=True) on CUDA, sampling stage: given the launcher's normalized rows
norm_dist and their prefix sums norm_prefix_sum, dest[d, s] for every distribution d and sample s.

Sample s of distribution d draws r = curand_uniform4().x of the Philox4x32-10 stream curand_init(seed, idx, offset) with
idx = d * gx * 128 + s (gx = ceil(n_sample / 128); the launcher's fixed 128-thread blocks and one grid row per
distribution, so idx is upstream's stream index for (d, s)). .x is output word offset % 4 of counter (offset / 4, 0,
idx lo, idx hi) under key (seed lo, seed hi); r = x * 2^-32 + 2^-33. The bucket is the first i with
norm_prefix_sum[d, i] >= r (the lower bound of r in the prefix sums; K - 1 if none), then moved down to the last i >= 1
not after it with norm_dist[d, i] != 0 (0 if there is none), as binarySearchForMultinomial defines. Philox uses 64-bit
integer ops that never overflow (16-bit limbs for the 32 x 32 -> 64 products).
"""
import torch

M32 = 0xFFFFFFFF
W0, W1 = 0x9E3779B9, 0xBB67AE85      # PHILOX_W32_0/1
K0, K1 = 0xD2511F53, 0xCD9E8D57      # PHILOX_M4x32_0/1
BLOCK = 128                          # dim3 block(128), MultinomialKernel.cu L216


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
    """curand4(state).x (= the first curand()) after curand_init(seed, subsequence, offset)."""
    z = subsequence & M32
    w = (subsequence >> 32) & M32
    n = offset // 4
    c0 = torch.zeros_like(z) + (n & M32)
    c1 = torch.zeros_like(z) + ((n >> 32) & M32)
    return _philox(c0, c1, z, w, seed & M32, (seed >> 32) & M32)[offset & 3]


def reference(norm_prefix_sum, norm_dist, seed, offset, captured, total_samples):
    assert captured == 0                # PhiloxCudaState not captured: seed_.val / offset_.val are the stream
    D, K = norm_dist.shape
    S = total_samples
    gx = (S - 1) // BLOCK + 1
    assert D <= 65535                   # grid.y = numDist: one distribution per thread
    dev = norm_dist.device
    d = torch.arange(D, device=dev, dtype=torch.int64).view(D, 1)
    s = torch.arange(S, device=dev, dtype=torch.int64).view(1, S)
    idx = d * (gx * BLOCK) + s                                              # [D, S]
    r = _curand_first(seed, idx, offset).to(torch.float32) * (2.0 ** -32) + (2.0 ** -33)
    i = torch.arange(K, device=dev, dtype=torch.int64)
    ge = norm_prefix_sum.unsqueeze(1) >= r.unsqueeze(2)                     # [D, S, K]
    start = torch.where(ge, i, K).amin(dim=2)
    start = torch.where(start == K, K - 1, start)
    cand = (i >= 1) & (i <= start.unsqueeze(2)) & (norm_dist.unsqueeze(1) != 0)
    return torch.where(cand, i, 0).amax(dim=2)
