# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/topk/example_topk.py (tl_topk L17-L50, ref_program L53-L56 = torch.topk)
"""MoE top-k gate selection: logits [320, 128] f32, top 6 per row, descending.
Written as repeated selection: gate_k = max of the remaining values, index_k = the largest index holding it, then every
entry equal to it is retired (set to -10000) - torch.topk(logits, 6) for rows with distinct values above -10000."""
import torch


def reference(logits):
    x = logits
    col = torch.arange(x.shape[1], device=x.device, dtype=torch.int32).view(1, -1)
    gates, idx = [], []
    for _ in range(6):
        m = torch.amax(x, dim=1, keepdim=True)
        eq = x == m
        gates.append(m)
        idx.append(torch.amax(torch.where(eq, col, -1), dim=1, keepdim=True))
        x = torch.where(eq, -10000.0, x)
    return torch.cat(gates, dim=1), torch.cat(idx, dim=1)
