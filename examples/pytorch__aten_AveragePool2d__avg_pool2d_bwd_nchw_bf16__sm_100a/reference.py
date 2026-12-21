# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/AveragePool2d.cu
# avg_pool2d backward (kernel 3, stride 2, padding 1, count_include_pad: divisor 9): grad_in[h, w] = sum over the pooling
# windows (ph, pw) that contain (h, w) of grad_out[ph, pw] / 9, accumulated in float. Window ph covers rows 2 ph - 1 .. 2 ph + 1,
# so row h is covered by ph = h // 2 and, for odd h, also by ph = h // 2 + 1 (when < 16). The up to 2 x 2 contributions are
# one flat sum over 4 taps (a, b); taps outside the windows contribute 0.
import torch


def reference(grad_out):
    g = grad_out.float() / 9
    oh = g.shape[2]
    r = torch.arange(2 * oh, device=grad_out.device)
    base = r // 2
    taps = []
    for a in (0, 1):
        ph = base + a
        vh = (ph < oh) if a == 0 else (ph < oh) & (r % 2 == 1)
        ph = ph.clamp(max=oh - 1)
        for b in (0, 1):
            pw = base + b
            vw = (pw < oh) if b == 0 else (pw < oh) & (r % 2 == 1)
            pw = pw.clamp(max=oh - 1)
            v = g[:, :, ph.reshape(-1, 1), pw.reshape(1, -1)]
            m = vh.reshape(-1, 1) & vw.reshape(1, -1)
            taps.append(torch.where(m, v, torch.zeros_like(v)))
    return torch.stack(taps, dim=-1).sum(dim=-1).to(grad_out.dtype)
