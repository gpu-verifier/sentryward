# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/tests/kernels/moe/test_topk_softplus_sqrt.py
# (_torch_topk_softplus_sqrt) and csrc/moe/topk_softplus_sqrt_kernels.cuh (topkGatingSoftplusSqrt, non-hash path)
"""vLLM fused top-k with sqrt(softplus) scoring (DeepSeek-V4 style), with correction bias, renormalize and routed scaling.
Per row r:
  s = sqrt(softplus(x)), softplus(x) = x if x > 20 else log(1 + exp(x))  (kernel threshold 20, beta 1)
  choice = s + bias
  for j < k: e_j = argmax(choice) with ties to the lowest expert (upstream: stable descending argsort); choice[e_j] = -10000
  w_j = s[e_j];  topk_weights = w * scale / (sum_j w_j if > 0 else 1);  topk_ids = e_j - start_expert;
  token_expert_indices[r, j] = j * num_rows + r.
The kernel's NaN-to-zero clamp of s is the identity on real values and is omitted.
"""
import torch


def reference(gating_output, e_score_correction_bias, num_rows, k, start_expert, renormalize, routed_scaling_factor):
    x = gating_output.float()
    rows, experts = x.shape
    sp = torch.where(x > 20.0, x, torch.log(1.0 + torch.exp(x)))
    s = torch.sqrt(sp)
    choice = s + e_score_correction_bias.unsqueeze(0)
    column = torch.arange(experts, device=x.device)
    weights, chosen = [], []
    for _ in range(k):
        best = choice.amax(dim=-1, keepdim=True)
        expert = torch.where(choice == best, column, experts).amin(dim=-1)
        weights.append(s.gather(1, expert[:, None])[:, 0])
        chosen.append(expert)
        choice = torch.where(column[None, :] == expert[:, None], -10000.0, choice)
    weight = torch.stack(weights, dim=-1)
    expert = torch.stack(chosen, dim=-1)
    if renormalize:
        total = weight.sum(dim=-1, keepdim=True)
        weight = weight * routed_scaling_factor / torch.where(total > 0, total, 1.0)
    else:
        weight = weight * routed_scaling_factor
    ids = (expert - start_expert).to(torch.int32)
    source_rows = (torch.arange(k, device=x.device)[None, :] * num_rows
                   + torch.arange(rows, device=x.device)[:, None]).to(torch.int32)
    return weight, ids, source_rows
