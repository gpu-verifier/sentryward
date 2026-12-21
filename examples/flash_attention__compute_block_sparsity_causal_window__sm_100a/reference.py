# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/compute_block_sparsity.py
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/tests/cute/mask_mod_definitions.py#L60-L80
"""Block sparsity of the sliding-window mask (window_left 256, window_right 0, offset 0) with 5-point fast sampling.

For m block m and n block n (tile 128, seqlen 2048): samples (q, kv) = (m0, n0), (m0, n1), (m2, n0), (m2, n1), (mc, nc)
with m0 = 128m, m2 = min(m0 + 127, 2047), mc = m0 + min(2048 - m0, 128) // 2, n0 = 128n, n1 = min(n0 + 127, 2047),
nc = n0 + min(2048 - n0, 128) // 2; mask(q, kv) = (kv >= q - 256) & (kv <= q). A block is partial if some sample is masked
and some unmasked, full if all are unmasked. Per (b, h, m): partial block indices in increasing n, full ones likewise;
counts. Entries of the index rows past the counts are not written (they keep the input values).
The j-th listed block is found with an inclusive prefix count (a sum against a lower-triangular indicator).
"""
import torch


def reference(mask_block_idx, full_block_idx):
    b, h, mb, nb = mask_block_idx.shape
    seqlen, tile, left = 2048, 128, 256
    z = torch.zeros_like(mask_block_idx)                            # (b, h, m, n) int32 zeros
    m = z + torch.arange(mb, dtype=torch.int32, device=z.device).reshape(1, 1, mb, 1)
    n = z + torch.arange(nb, dtype=torch.int32, device=z.device).reshape(1, 1, 1, nb)
    m0 = m * tile
    m2 = torch.clamp(m0 + tile - 1, max=seqlen - 1)
    mc = m0 + torch.floor_divide(torch.clamp(seqlen - m0, max=tile), 2)
    n0 = n * tile
    n1 = torch.clamp(n0 + tile - 1, max=seqlen - 1)
    nc = n0 + torch.floor_divide(torch.clamp(seqlen - n0, max=tile), 2)
    pts = [(m0, n0), (m0, n1), (m2, n0), (m2, n1), (mc, nc)]
    vals = [((kv >= q - left) & (kv <= q)).to(torch.int32) for q, kv in pts]
    nun = vals[0] + vals[1] + vals[2] + vals[3] + vals[4]          # number of unmasked samples
    partial = ((nun > 0) & (nun < 5)).to(torch.int32)
    full = (nun == 5).to(torch.int32)
    # prefix[.., j] = sum_{n <= j} x[.., n]
    tri = (torch.arange(nb, device=z.device).reshape(nb, 1) <= torch.arange(nb, device=z.device).reshape(1, nb)).to(torch.int32)   # (n, j)

    def listing(x, init):
        prefix = (x.unsqueeze(-1) * tri.reshape(1, 1, 1, nb, nb)).sum(dim=3)                       # (b, h, m, j)
        cnt = x.sum(dim=3)
        slot = torch.arange(nb, dtype=torch.int32, device=z.device).reshape(1, 1, 1, nb)
        # value of slot j: the n with x[n] = 1 and prefix[n] = j + 1
        hit = (x.unsqueeze(-1) * (prefix.unsqueeze(-1) == (slot + 1).unsqueeze(3)).to(torch.int32))  # (b,h,m,n,j)
        val = (hit * n.unsqueeze(-1)).sum(dim=3)
        written = slot < cnt.unsqueeze(-1)
        return cnt.to(torch.int32), torch.where(written, val.to(torch.int32), init)

    mask_cnt, mask_idx = listing(partial, mask_block_idx)
    full_cnt, full_idx = listing(full, full_block_idx)
    return mask_cnt, mask_idx, full_cnt, full_idx
