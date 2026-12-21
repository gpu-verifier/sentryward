# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/MultiLabelMarginCriterion.cu
# multilabel_margin_loss per sample k (targets without -1 terminator): is_target[k, d] = 1 if d occurs in target[k] else 0;
# output_tmp[k] = (sum_j sum_{d not a target} max(0, 1 - x[k, target[k, j]] + x[k, d]) / dim) / nframe.
import torch


def reference(x, target):
    nf, d = x.shape
    hit = (target.unsqueeze(2) == torch.arange(d, device=x.device).reshape(1, 1, d)).float()   # [nf, j, d]
    is_t = hit.amax(dim=1)
    xt = x.gather(1, target)                                                  # x[k, t_kj]
    z = 1 - xt.unsqueeze(2) + x.unsqueeze(1)                                  # [nf, j, d]
    keep = (is_t.unsqueeze(1) == 0) & (z > 0)
    s = torch.where(keep, z, torch.zeros_like(z)).reshape(nf, d * d).sum(dim=1)
    return (s / d) / nf, is_t
