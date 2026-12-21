# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/DilatedMaxPool2d.cu
# max_pool_forward_nchw: max over the in-range part of each 3 x 3 window (stride 2, padding 1) and the flat index h * W + w of
# its first maximum in row-major window order (strict > update). Written with supported ops: clamping a window coordinate
# into [0, H) only repeats an in-window element, so the maximum is unchanged, and the first maximum is the smallest flat index
# among the positions equal to the maximum (ideal-real values; the kernel's NaN rule is outside this semantics).
import torch


def reference(x):
    b, c, h, w = x.shape
    oh, ow = h // 2, w // 2
    vals, poss = [], []
    for dh in range(3):
        rh = (torch.arange(oh, device=x.device) * 2 - 1 + dh).clamp(0, h - 1)
        for dw in range(3):
            rw = (torch.arange(ow, device=x.device) * 2 - 1 + dw).clamp(0, w - 1)
            vals.append(x.index_select(2, rh).index_select(3, rw))
            poss.append(rh.view(oh, 1) * w + rw.view(1, ow))
    v = torch.stack(vals, dim=0)
    m = v.amax(dim=0)
    big = h * w
    idx = torch.stack([torch.where(vals[i] == m, poss[i], big) for i in range(9)], dim=0).amin(dim=0)
    return m, idx
