# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/RNN.cu
# _thnn_fused_lstm_cell forward: per gate k in (i, f, c, o): pre_k = igates[:, k] + hgates[:, k] + b_ih[k] + b_hh[k] (float);
# i, f, o = sigmoid(pre) = 1 / (1 + exp(-pre)); c = tanh(pre); cy = f * cx + i * c; hy = o * tanh(cy);
# workspace = [i, f, c, o] (fp16). tanh(x) is written as 2 / (1 + exp(-2 x)) - 1.
import torch


def _sig(x):
    return 1.0 / (1.0 + torch.exp(-x))


def _tanh(x):
    return 2.0 / (1.0 + torch.exp(-2.0 * x)) - 1.0


def reference(igates, hgates, cx, b_ih, b_hh):
    h = cx.shape[1]
    pre = [igates[:, k * h:(k + 1) * h].float() + hgates[:, k * h:(k + 1) * h].float()
           + b_ih[k * h:(k + 1) * h].float() + b_hh[k * h:(k + 1) * h].float() for k in range(4)]
    ig, fg, cg, og = _sig(pre[0]), _sig(pre[1]), _tanh(pre[2]), _sig(pre[3])
    cy = fg * cx.float() + ig * cg
    hy = og * _tanh(cy)
    ws = torch.cat([ig, fg, cg, og], dim=1)
    return hy.half(), cy.half(), ws.half()
