# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_mhc/example_mhc_post.py (mhc_post_ref: bmm(comb_res_mix^T, residual) + x * post_layer_mix)
"""out[n, o, h] = sum_i a[n, i, o] * b[n, i, h] + c[n, o] * d[n, h], rounded to bf16."""
import torch


def reference(a, b, c, d):
    term2 = torch.bmm(a.transpose(1, 2), b.float())
    return (d.float().unsqueeze(-2) * c.unsqueeze(-1) + term2).to(torch.bfloat16)
