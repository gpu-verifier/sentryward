# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/kpool/example_glm53_kpool_topk_transform.py (glm53_kpool_transform_kernel L26-L100, identity mode; glm53_kpool_topk_transform_reference L259-L295)
"""Selected-pool expansion + tail append (identity transform): rows 16, token_topk 2048, pool_size 4, out_cols 2051.
For column c: history columns (c < 4 * min(count, 512)) take token group*4 + c % 4 where group = start + c // 4 when the row
has at most 512 pools, else selected_pools[row, c // 4]; the next seq_len - 4 * end columns take the tail tokens
4 * end + (c - history); remaining columns are -1 (upstream reference, written with selected pools as the input)."""
import torch


def reference(pool_starts, pool_ends, selected_pools, seq_lens):
    R = pool_starts.shape[0]
    C = 2051
    col = torch.arange(C, device=pool_starts.device, dtype=torch.int32).view(1, C)
    start = pool_starts.view(R, 1)
    end = pool_ends.view(R, 1)
    count = end - start
    sel = torch.clamp(count, max=512)
    hist = sel * 4
    tail_start = end * 4
    tail_count = seq_lens.view(R, 1) - tail_start
    rank = torch.clamp(col // 4, max=511).long()
    chosen = selected_pools[:, rank.view(-1)]                                   # [R, C]
    group = torch.where(count <= 512, start + col // 4, chosen)
    h = group * 4 + col % 4
    t = tail_start + col - hist
    return torch.where(col < hist, h, torch.where(col < hist + tail_count, t, -1))
