# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/FractionalMaxPool2d.cu
# fractional_max_pool2d forward: for output (oh, ow) of plane (b, c) the window starts at
# get_interval(sample, o, 32, 16, 2) = int((o + sample) * alpha) - int(sample * alpha), alpha = (32 - 2) / (16 - 1) = 2, and
# 32 - 2 for the last output (sample [.., 0] for W, [.., 1] for H); value = max of the 2 x 2 window, index = flat h * 32 + w of
# its first maximum in row-major window order (strict > update; ideal-real values, the NaN rule is outside this semantics).
import torch


def reference(x, samples):
    b, c, h, w = x.shape
    o = 16
    ar = torch.arange(o, device=x.device)
    alpha = (h - 2) / (o - 1)

    def start(s):
        st = ((ar.view(1, 1, o) + s.view(b, c, 1)) * alpha).to(torch.int64) - (s.view(b, c, 1) * alpha).to(torch.int64)
        return torch.where(ar.view(1, 1, o) == o - 1, h - 2, st)

    sw = start(samples[:, :, 0])
    sh = start(samples[:, :, 1])
    flat = x.reshape(b, c, h * w)
    vals, poss = [], []
    for dh in range(2):
        for dw in range(2):
            pos = (sh.view(b, c, o, 1) + dh) * w + sw.view(b, c, 1, o) + dw
            vals.append(torch.gather(flat, 2, pos.reshape(b, c, o * o)).reshape(b, c, o, o))
            poss.append(pos)
    m = torch.stack(vals, dim=0).amax(dim=0)
    big = h * w
    idx = torch.stack([torch.where(vals[i] == m, poss[i], big) for i in range(4)], dim=0).amin(dim=0)
    return m, idx
