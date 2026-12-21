# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/
#   cpp/tensorrt_llm/kernels/speculativeDecoding/chainSpeculativeSamplingKernels.h L30-L60 (contract: accept draft i
#   with probability min(1, p_target / p_draft), replace the first rejected position by a sample from
#   norm(max(0, p_target - p_draft)), bonus token from the last target when all are accepted; each request draws from the
#   Philox subsequence its own offset names; output layout accepted tokens, corrected/bonus token, then -1; count + 1),
#   cpp/tensorrt_llm/kernels/speculativeDecoding/chainSpeculativeSamplingKernels.cu L97-L251 (curand_init(seed[row],
#   kPerRowSubsequenceBase | offset[row], 0) L129-L130, accept test u * pDraft < pTarget L131-L146, sU = 1 - u L149,
#   residual / target-only choice L160-L182, inverse-CDF search with threshold sU * total L184-L240, fallback to the last
#   token with mass L232-L243, outputs L241-L250),
#   cpp/tensorrt_llm/kernels/fusedSampling/fusedSamplingKernels.h L29-L33 (kPerRowSubsequenceBase = 2^63).
# RNG: cuRAND (CUDA 13.2) curand_kernel.h curand_init L1022-L1037, skipahead_sequence L995, curand L888;
#      curand_philox4x32_x.h curand_Philox4x32_10 L160-L195; curand_uniform.h _curand_uniform L69-L72.
"""trtllm::chain_speculative_sampling (chain speculative verification of batch rows with per-request seed and offset).

Request b's uniforms are the consecutive curand_uniform draws of curand_init(seed[b], 2^63 | offset[b], 0): key = (seed
lo, seed hi), counter = (n, 0, offset lo, offset hi | 2^31) for block n, words x, y, z, w in order, u = x * 2^-32 + 2^-33.
Draw i (i < D) tests draft token t_i: accepted iff u_i * draft[b, i, t_i] < target[b, i, t_i]; pos = the number of
leading accepted tokens. The resample uses the next draw (index pos + 1 if pos < D, else D) as s = 1 - u. The
distribution is the residual max(target[b, pos] - draft[b, pos], 0), or target[b, pos] itself when pos = D or the
residual has no positive mass; with its total mass T and exact prefix sums cdf, the token is the first j with
value_j > 0 and cdf_j > s * T, else the last j with value_j > 0 (0 if none). Output row b: t_0 .. t_{pos-1}, the token,
then -1; count = pos + 1. Philox uses 64-bit integer ops that never overflow (16-bit limbs for the 32 x 32 -> 64
products); seed and offset are the kernel's input tensors.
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


def _draws(seed, offset, n):
    """The first n curand_uniform values of curand_init(seed, 2^63 | offset, 0), per row."""
    k0, k1 = seed & M32, (seed >> 32) & M32
    z = offset & M32
    w = ((offset >> 32) & 0x7FFFFFFF) + 0x80000000         # high word of 2^63 | offset
    words = []
    for blk in range((n + 3) // 4):
        words += list(_philox(torch.zeros_like(z) + blk, torch.zeros_like(z), z, w, k0, k1))
    return [x.to(torch.float32) * (2.0 ** -32) + (2.0 ** -33) for x in words[:n]]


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


def reference(draftProbs, draftTokenIds, targetProbs, seed, offset):
    B, D, V = draftProbs.shape
    dev = draftProbs.device
    u = _draws(seed, offset, D + 1)
    tok = draftTokenIds.to(torch.int64)
    pos = torch.zeros(B, device=dev, dtype=torch.int64)
    run = torch.ones(B, device=dev, dtype=torch.bool)
    for i in range(D):
        p_t = targetProbs[:, i, :].gather(1, tok[:, i:i + 1]).squeeze(1)
        p_d = draftProbs[:, i, :].gather(1, tok[:, i:i + 1]).squeeze(1)
        run = run & (u[i] * p_d < p_t)
        pos = pos + run.to(torch.int64)
    ridx = torch.where(pos < D, pos + 1, D)
    ur = u[D]
    for k in reversed(range(D)):
        ur = torch.where(ridx == k, u[k], ur)
    s = 1.0 - ur
    rows = torch.arange(B, device=dev, dtype=torch.int64)
    tgt = targetProbs[rows, pos]                                       # [B, V]
    drf = draftProbs[rows, torch.clamp(pos, max=D - 1)]
    resid = torch.clamp(tgt - drf, min=0.0)
    rsum = resid.sum(dim=1)
    target_only = (pos == D) | torch.where(rsum > 0, False, True)
    value = torch.where(target_only.unsqueeze(1), tgt, resid)
    total = torch.where(target_only, tgt.sum(dim=1), rsum)
    cdf = _cumsum(value)
    j = torch.arange(V, device=dev, dtype=torch.int64)
    first = torch.where((value > 0) & (cdf > (s * total).unsqueeze(1)), j, V).amin(dim=1)
    last = torch.where(value > 0, j, -1).amax(dim=1)
    pick = torch.where(first < V, first, torch.clamp(last, min=0))
    cols = []
    for i in range(D + 1):
        later = torch.where(pos == i, pick, -1)
        cols.append(torch.where(pos > i, tok[:, i], later) if i < D else later)
    return torch.stack(cols, dim=1).to(torch.int32), (pos + 1).to(torch.int32)
