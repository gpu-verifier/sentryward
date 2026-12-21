# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/utils.py#L1065-L1078
"""CuBlocksToBatchKernel: blocks_to_batch[i] = get_batch_from_cu_tensor(i, cu_total_blocks) for i < 64.

The binary search (lo=0, hi=batch; while lo < hi: mid=(lo+hi)//2; cu[mid+1] <= i ? lo=mid+1 : hi=mid) is written
out with a fixed number of masked steps (batch 8 needs at most 4), so it equals the kernel for any table values.
"""
import torch


def reference(cu_total_blocks):
    batch = cu_total_blocks.shape[0] - 1
    idx = torch.arange(64, dtype=torch.int32, device=cu_total_blocks.device)
    lo = torch.zeros_like(idx)
    hi = torch.zeros_like(idx) + batch
    for _ in range(4):
        active = lo < hi
        mid = torch.floor_divide(lo + hi, 2)
        val = cu_total_blocks[(mid + 1).clamp(max=batch).long()]
        go_right = val <= idx
        lo = torch.where(active & go_right, mid + 1, lo)
        hi = torch.where(active & (val > idx), mid, hi)
    return lo.to(torch.int32)
