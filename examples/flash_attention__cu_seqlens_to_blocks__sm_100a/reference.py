# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/cu_blocks_kernel.py#L12-L150
"""CuSeqlensToBlocksKernel without splits: cumulative number of 128-row tiles per batch.

cu_blocks[0] = 0; cu_blocks[b + 1] = sum_{j <= b} (seqlen_j + 127) // 128 with seqlen_j = cu_seqlens[j+1] - cu_seqlens[j]
(Python floor division on Int32, as the DSL lowers it; written as an arithmetic shift by 7), int32 arithmetic.
"""
import torch


def reference(cu_seqlens):
    batch = cu_seqlens.shape[0] - 1
    seqlen = cu_seqlens[1:] - cu_seqlens[:-1]
    blocks = torch.bitwise_right_shift(seqlen + 127, 7)  # floor((seqlen + 127) / 128), arithmetic shift
    outs = [torch.zeros_like(cu_seqlens[:1])]
    run = outs[0]
    for b in range(batch):
        run = run + blocks[b:b + 1]
        outs.append(run)
    return torch.cat(outs).to(torch.int32)
