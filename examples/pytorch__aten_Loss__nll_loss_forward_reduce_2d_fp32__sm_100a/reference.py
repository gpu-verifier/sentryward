# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/Loss.cu
# nll_loss, reduction 'mean', class weights (no ignored targets): total_weight = sum_i w[t_i];
# loss = sum_i (-(logp[i, t_i] * w[t_i])) / total_weight. 0-d outputs are returned with one element.
import torch


def reference(logp, target, weight):
    w = weight.index_select(0, target)
    x = logp.gather(1, target.unsqueeze(1)).squeeze(1)
    total = w.sum()
    loss = (-(x * w)).sum() / total
    return loss.reshape(1), total.reshape(1)
