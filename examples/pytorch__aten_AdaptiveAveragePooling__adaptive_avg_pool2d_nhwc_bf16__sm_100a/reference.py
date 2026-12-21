# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/AdaptiveAveragePooling.cu
# adaptive_avg_pool2d 16 -> 4: each output averages a 4 x 4 input window (start floor(o * 16 / 4), end ceil((o + 1) * 16 / 4));
# float sum times the bf16 factor 1 / 16 (exact), stored bf16. The two window axes are flattened into one reduction axis
# of 16 elements (same sum).
import torch


def reference(x):
    b, c, h, w = x.shape
    win = x.float().reshape(b, c, 4, h // 4, 4, w // 4).permute(0, 1, 2, 4, 3, 5).reshape(b, c, 4, 4, (h // 4) * (w // 4))
    return (win.sum(dim=-1) / 16).to(x.dtype)
