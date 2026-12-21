# Source (pytorch/pytorch @ 43c65fea9019d7722a5cbb4ef70313279bba9af2):
#  - selection: aten/src/ATen/native/sparse/cuda/ComputeSparseTile.h L48-L113 (LargestValuesGreedy: visit the 16 values
#    of each 4x4 tile in descending order, keep a value iff its row and its column hold < 2 kept values);
#    upstream's PyTorch reference of the same greedy: torch/sparse/_semi_structured_conversions.py L287-L314
#    (`tile.flatten().sort(descending=True, stable=True)`: among equal values the lower row-major tile index first).
#  - packed / packed_trans format: aten/src/ATen/native/sparse/cuda/SparseSemiStructuredPack.h L192-L255 (pack_4x4:
#    per row of a 4-column group two slots, kept values in column order, a lone kept value in slot 0 when it is in
#    columns 0-1 and in slot 1 when it is in columns 2-3, the empty slot 0; documented example L195-L201) and
#    L284-L299 / L325-L412 (packed row x, column y/2 + ...; packed_trans = the same packing of the transposed tile).
#  - threads_masks: the per-8x8 Tile8x8Masks {a, b, c, d} (Pack.h L24-L35, L405), bit (col + 4 * row) of each 4x4
#    tile; the same byte format as upstream's _compute_compressed_swizzled_bitmask (_semi_structured_conversions.py
#    L317-L358), [rows / 8, cols / 8, 8] uint8.
# Tie order: upstream leaves the CUDA tie order unspecified (_semi_structured_conversions.py L291-L295 says the
# CUDA backend sorts duplicates differently); this reference uses upstream's PyTorch reference order (stable
# descending sort). Written with rank counts.
import torch


def _select(x):
    """Greedy largest-values 2:4 selection of every 4x4 tile; returns the keep mask [R, C] as int64 (0/1)."""
    R, C = x.shape
    t = x.view(R // 4, 4, C // 4, 4).permute(0, 2, 1, 3).reshape(R // 4, C // 4, 16)     # tile, flat f = 4 * row + col
    f = torch.arange(16, device=x.device)
    before = (f.view(1, 16) < f.view(16, 1))                                              # [f, g]: g < f
    vf, vg = t.unsqueeze(3), t.unsqueeze(2)                                               # [.., f, 1], [.., 1, g]
    rank = torch.where(vg > vf, 1, 0).sum(dim=3) + torch.where((vg == vf) & before, 1, 0).sum(dim=3)   # 0 = largest
    rowcnt = torch.zeros_like(rank[..., :4])
    colcnt = torch.zeros_like(rank[..., :4])
    keep = torch.zeros_like(rank)
    for k in range(16):                                    # the value of rank k, in descending order
        oh = torch.where(rank == k, 1, 0)                  # [.., 16] one-hot
        oh4 = oh.view(R // 4, C // 4, 4, 4)
        r1 = oh4.sum(dim=3)                                # its row (one-hot over 4)
        c1 = oh4.sum(dim=2)                                # its column
        rc = (rowcnt * r1).sum(dim=2, keepdim=True)
        cc = (colcnt * c1).sum(dim=2, keepdim=True)
        sel = torch.where((rc < 2) & (cc < 2), 1, 0)       # [.., 1]
        rowcnt = rowcnt + r1 * sel
        colcnt = colcnt + c1 * sel
        keep = keep + oh * sel
    return keep.view(R // 4, C // 4, 4, 4).permute(0, 2, 1, 3).reshape(R, C)


def _pack(x, keep):
    """pack_4x4 format, rows of x: [R, C] -> [R, C / 2]."""
    R, C = x.shape
    v = x.reshape(R, C // 4, 4)
    s = keep.reshape(R, C // 4, 4) == 1
    x0, x1, x2, x3 = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
    s0, s1, s2, s3 = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    slot0 = torch.where(s0, x0, torch.where(s1, x1, torch.where(s2 & s3, x2, 0)))
    slot1 = torch.where(s3, x3, torch.where(s2, x2, torch.where(s0 & s1, x1, 0)))
    return torch.stack([slot0, slot1], dim=2).reshape(R, C // 2)


def reference(input):
    x = input
    R, C = x.shape
    keep = _select(x)
    packed = _pack(x, keep)
    packed_trans = _pack(x.transpose(0, 1), keep.transpose(0, 1))
    # threads_masks[R/8, C/8, 8]: tiles a, b, c, d of each 8x8 block, each uint16 (bit col + 4 * row) little endian.
    m = keep.view(R // 8, 2, 4, C // 8, 2, 4).permute(0, 3, 1, 4, 2, 5).reshape(R // 8, C // 8, 4, 2, 8)
    byte = m[..., 0]
    for b in range(1, 8):
        byte = byte + m[..., b] * (1 << b)
    threads_masks = byte.reshape(R // 8, C // 8, 8).to(torch.uint8)
    return packed, packed_trans, threads_masks
