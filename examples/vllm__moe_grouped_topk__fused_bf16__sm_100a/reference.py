# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py#L92-L180
# (grouped_topk torch path) and csrc/moe/grouped_topk_kernels.cu (grouped_topk_fused_small_expert_count_kernel: renorm by sum + 1e-20)
"""DeepSeek-V3 grouped top-k routing (noaux_tc, sigmoid scoring, correction bias).
Per token: s = sigmoid(x); b = s + bias; group score = sum of the two largest b in each group; keep the topk_group best groups;
choose the topk experts with the largest b among the kept groups; weight = s[e] * routed_scaling_factor / (sum_j s[e_j] + 1e-20).
Selection ties go to the lower index (torch.topk leaves ties unspecified). sigmoid(x) = 1 / (1 + exp(-x))."""
import torch


def _argmax_low(v, n):
    col = torch.arange(n, device=v.device)
    best = v.amax(dim=-1, keepdim=True)
    return torch.where(v == best, col, n).amin(dim=-1)


def reference(gating_output, bias, n_group, topk_group, topk, routed_scaling_factor):
    x = gating_output.float()
    rows, experts = x.shape
    per = experts // n_group
    s = 1.0 / (1.0 + torch.exp(-x))
    b = s + bias.unsqueeze(0)
    bg = b.reshape(rows, n_group, per)
    col = torch.arange(per, device=x.device)
    m1 = bg.amax(dim=-1)
    i1 = _argmax_low(bg, per)
    m2 = torch.where(col[None, None, :] == i1[:, :, None], float("-inf"), bg).amax(dim=-1)
    gs = m1 + m2
    gcol = torch.arange(n_group, device=x.device)
    keep = gcol[None, :] < 0
    for _ in range(topk_group):
        g = _argmax_low(gs, n_group)
        hit = gcol[None, :] == g[:, None]
        keep = keep | hit
        gs = torch.where(hit, float("-inf"), gs)
    choice = torch.where(keep[:, :, None], bg, float("-inf")).reshape(rows, experts)
    ecol = torch.arange(experts, device=x.device)
    weights, chosen = [], []
    for _ in range(topk):
        e = _argmax_low(choice, experts)
        weights.append(s.gather(1, e[:, None])[:, 0])
        chosen.append(e)
        choice = torch.where(ecol[None, :] == e[:, None], float("-inf"), choice)
    w = torch.stack(weights, dim=-1)
    ids = torch.stack(chosen, dim=-1).to(torch.int32)
    w = w * routed_scaling_factor / (w.sum(dim=-1, keepdim=True) + 1e-20)
    return w, ids
