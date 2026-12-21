# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/fusedmoe/example_fusedmoe_tilelang.py
#   moe_forward_tilelang_routed L91-L225, step 1 (entry moe_forward_tilelang_routed_kernel, L144-L190): for the stacked
#   routed token rows (expert-sorted, MoE.forward L339-L362: group_sizes = per-expert counts, group_offsets = exclusive
#   cumsum), up_logits[r, :] = silu(input[r] W_gate[e(r)]^T) * (input[r] W_up[e(r)]^T), e(r) = the expert whose row group
#   [group_offsets[e], group_offsets[e] + group_sizes[e]) holds r. group_padded_offsets / group_idx_for_bx (L364-L382) are
#   host-derived block metadata of the kernel's tiling, not part of the operator.
# Upstream test reference: examples/fusedmoe/example_fusedmoe_torch.py ExpertTorch.forward L20-L23
#   (gate = SiLU(W_gate(x)); W_down(gate * W_up(x))): up_logits is its intermediate gate * W_up(x) for expert e's tokens
#   (moe_infer L66-L91); main() L476-L492 compares the full MoE output with ref_kernel.
"""Routed MoE step 1 (gate/up projection + SiLU-and-mul) over expert-grouped token rows.

up_logits[r, j] = fp16( silu(g) * u ),  g = sum_k x[r, k] Wg[e(r), j, k],  u = sum_k x[r, k] Wu[e(r), j, k],
silu(g) = g / (1 + exp(-g)). Computed in float with one output rounding (the
fp16 output store), as the earlier silu-and-mul references. The expert selection is written as a masked sum over the 8
experts (row r belongs to exactly one group for upstream's metadata; a gather of [512, 2048, 7168] weights would not fit
the eager check). Rows outside every group would be 0 here; upstream's group sizes sum to group_sum, so none exist.
"""
import torch


def reference(input, routed_expert_gate, routed_expert_up, group_offsets, group_sizes):
    x = input.float()
    rows = torch.arange(x.shape[0], device=x.device, dtype=torch.int32).unsqueeze(1)    # [R, 1]
    start = group_offsets.unsqueeze(0)                                                   # [1, E]
    member = (rows >= start) & (rows < start + group_sizes.unsqueeze(0))                 # [R, E]
    out = torch.zeros(x.shape[0], routed_expert_gate.shape[1], dtype=torch.float32, device=x.device)
    for e in range(routed_expert_gate.shape[0]):
        g = x @ routed_expert_gate[e].float().t()
        u = x @ routed_expert_up[e].float().t()
        h = g / (1.0 + torch.exp(-g)) * u
        out = out + torch.where(member[:, e:e + 1], h, torch.zeros_like(h))
    return out.to(torch.float16)
