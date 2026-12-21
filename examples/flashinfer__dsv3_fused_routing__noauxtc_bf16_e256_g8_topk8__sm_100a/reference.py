# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/model_optimizations/test_dsv3_fused_routing.py
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/csrc/fused_moe/noAuxTcKernels.cu
# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/csrc/fused_moe/moeTopKFuncs.cuh
"""DeepSeek-V3 no-aux-loss routing (noaux_tc): per token,
    sig = sigmoid(scores), biased = sig + bias
    group score = sum of the two largest biased scores of each group of 32 experts
    keep the 4 best groups; take the 8 best biased experts among them
    values = sig[idx] / (sum(sig[idx]) + 1e-20) * routed_scaling_factor  (bf16), indices int32
Order: descending biased score; ties go to the smaller index (the kernel's packed key = value bits << 16 | 65535 - idx),
the same order as a stable descending sort. Written with pairwise ranks (rank_i = #{j : v_j > v_i or (v_j == v_i and j < i)}).
"""
import torch


def _rank(v):
    """Position of each element of the last axis in a stable descending sort."""
    n = v.shape[-1]
    idx = torch.arange(n, device=v.device)
    a = v.unsqueeze(-1)            # v_i  [..., n, 1]
    b = v.unsqueeze(-2)            # v_j  [..., 1, n]
    before = (b > a) | ((b == a) & (idx.reshape(1, n) < idx.reshape(n, 1)))
    return before.to(torch.int32).sum(dim=-1)


def reference(scores, bias, routed_scaling_factor):
    T, E = scores.shape
    G, TG, K = 8, 4, 8
    sig = 1.0 / (1.0 + torch.exp(-scores.float()))       # sigmoid_accurate (noAuxTcKernels.cu L34-L37)
    biased = sig + bias.float().unsqueeze(0)
    grouped = biased.reshape(T, G, E // G)
    group_score = torch.where(_rank(grouped) < 2, grouped, torch.zeros_like(grouped)).sum(dim=-1)    # [T, G]
    group_keep = _rank(group_score) < TG                                                              # [T, G]
    expert_keep = (group_keep.unsqueeze(-1) & torch.ones(T, G, E // G, dtype=torch.bool, device=scores.device)).reshape(T, E)
    masked = torch.where(expert_keep, biased, float("-inf"))
    rank = _rank(masked)                                                                              # [T, E]
    onehot = rank.unsqueeze(1) == torch.arange(K, device=scores.device, dtype=torch.int32).reshape(1, K, 1)  # [T, K, E]
    experts = torch.arange(E, device=scores.device, dtype=torch.int32).reshape(1, 1, E)
    idx = torch.where(onehot, experts, torch.zeros_like(experts)).sum(dim=-1)                         # [T, K]
    sel = torch.where(onehot, sig.unsqueeze(1), torch.zeros_like(sig.unsqueeze(1))).sum(dim=-1)        # [T, K]
    values = sel * routed_scaling_factor / (sel.sum(dim=-1, keepdim=True) + 1e-20)
    return values.to(torch.bfloat16), idx.to(torch.int32)
