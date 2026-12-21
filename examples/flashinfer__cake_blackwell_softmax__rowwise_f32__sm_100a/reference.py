# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/csrc/cake_blackwell_softmax_rowwise.cu
"""flashinfer.sampling.softmax (Cake rowwise program): probs[r, i] = exp(x[r, i] / T - max) / sum_j exp(x[r, j] / T - max)."""
import torch


def reference(logits, temperature):
    x = logits * (1.0 / temperature)
    m = x.amax(dim=-1, keepdim=True)
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
