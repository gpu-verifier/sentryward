# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/flashinfer/kda_kernels/kda_chunked_bt16.py
"""FlashInfer KDA chunked BT16 packed_metadata_kernel with generate_seq_order: seq_order = the sequence indices in stable
descending-length order (odd-even transposition sort; kernel comment "Stable descending-length order").
len_i = cu_seqlens[i+1] - cu_seqlens[i]; rank_i = #{j : len_j > len_i or (len_j == len_i and j < i)}; seq_order[rank_i] = i.
"""
import torch


def reference(cu_seqlens):
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    n = lens.shape[0]
    idx = torch.arange(n, device=cu_seqlens.device)
    li = lens.reshape(n, 1)
    lj = lens.reshape(1, n)
    before = (lj > li) | ((lj == li) & (idx.reshape(1, n) < idx.reshape(n, 1)))
    rank = before.to(torch.int64).sum(dim=1)                                   # rank of sequence i
    hit = rank.reshape(1, n) == idx.reshape(n, 1)                              # [slot r, sequence i]
    return (hit.to(torch.int64) * idx.reshape(1, n)).sum(dim=1).to(torch.int32)
