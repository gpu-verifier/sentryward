# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/cache_kernels.cu (gather_and_maybe_dequant_cache_page,
#         map_gather_page_task); tests/kernels/attention/test_cache.py test_gather_and_maybe_dequant_cache_mla (reference gather loop)
"""MLA context gather (auto dtype, no seq_starts): output token t of request r (cu[r] <= t < cu[r+1], both clipped to
num_tokens) with offset o = t - cu[r] copies src_cache[block_table[r, o // bs], o % bs] when o // bs < block_table width;
other output rows keep their contents. Written for nondecreasing cu_seq_lens (cumulative lengths)."""
import torch


def reference(src_cache, dst, block_table, cu_seq_lens, num_tokens):
    nb, bs, e = src_cache.shape
    r, w = block_table.shape
    t = torch.arange(dst.shape[0], device=dst.device)
    cu = torch.clamp(cu_seq_lens.to(torch.int64), max=num_tokens)
    flat = src_cache.reshape(nb * bs, e)
    out = dst
    for q in range(r):
        o = t - cu[q]
        live = (t >= cu[q]) & (t < cu[q + 1])
        lb = torch.floor_divide(torch.clamp(o, min=0), bs)
        copy = live & (lb < w)
        block = block_table[q][torch.clamp(lb, 0, w - 1)].to(torch.int64)
        row = block * bs + (torch.clamp(o, min=0) - lb * bs)
        out = torch.where(copy.unsqueeze(-1), flat[torch.clamp(row, 0, nb * bs - 1)], out)
    return out
