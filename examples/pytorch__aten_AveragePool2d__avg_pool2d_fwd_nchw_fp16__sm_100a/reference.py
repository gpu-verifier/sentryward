# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/AveragePool2d.cu
# avg_pool2d_out_cuda_frame: float sum over each 2 x 2 window divided by pool_size = 4 (no padding), stored fp16.
# The two window axes are flattened into one reduction axis of 4 elements (same sum).
import torch


def reference(x):
    b, c, h, w = x.shape
    win = x.float().reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h // 2, w // 2, 4)
    return (win.sum(dim=-1) / 4).to(x.dtype)
