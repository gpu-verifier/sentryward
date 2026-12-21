# Source (pinned NVIDIA/TensorRT-LLM bfc62e8e33436c4846ce0787d63aef964ad322d5):
#   tensorrt_llm/_torch/moe/fused_moe/routing.py L497-L588 (Deepseekv3RoutingImpl.get_scores / noaux_tc, the
#     non-fused PyTorch path = the reference of tests/unittest/_torch/kernels/parallel_hw_agnostic/test_noaux_tc.py
#     L54-L82, fuse_routing_kernel=False)
#   cpp/tensorrt_llm/kernels/noAuxTcKernels.cu L99-L187 (fused kernel, grouped path) for the argument meanings only.
"""DeepSeek-V3 noaux_tc routing, upstream PyTorch reference semantics, per token:
    sig = sigmoid(logits) (fp32), biased = sig + e_score_correction_bias
    group_scores = sum of the 2 largest biased scores of each of the 8 groups of 32 experts
    keep the topk_group = 4 best groups; topk_idx = the 8 best biased experts among them (others -inf)
    scores = sig * onehot(topk_idx); scores = scores / (sum(scores) + 1e-20) * routed_scaling_factor
    topk_values, topk_indices = torch.topk(scores, k=8, largest=True)   (sorted=True default)
Output order = the fused kernel's documented order: descending biased score among the selected experts; upstream's reference order (descending final weight) differs only in order. torch.topk does not define
the order among equal values; ties are unspecified upstream and resolved here lowest index first (stable descending
sort). The upstream test compares only the sorted values (test_noaux_tc.py L73-L82).
Written with pairwise ranks (rank_i = #{j : v_j > v_i or (v_j == v_i and j < i)})
no sort/topk/scatter; sigmoid written as 1 / (1 + exp(-x)).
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


def reference(logits, e_score_correction_bias, routed_scaling_factor):
    T, E = logits.shape
    G, TG, K = 8, 4, 8                                    # n_group, topk_group, top_k (input.json params 5-7)
    sig = 1.0 / (1.0 + torch.exp(-logits.float()))       # F.sigmoid (routing.py L500)
    biased = sig + e_score_correction_bias.float().unsqueeze(0)
    grouped = biased.reshape(T, G, E // G)
    # sum of torch.topk(k=2) values (L552-L558): the two largest values, independent of tie order
    group_scores = torch.where(_rank(grouped) < 2, grouped, torch.zeros_like(grouped)).sum(dim=-1)       # [T, G]
    group_keep = _rank(group_scores) < TG                                                                # L560-L566
    score_mask = (group_keep.unsqueeze(-1) & torch.ones(T, G, E // G, dtype=torch.bool, device=logits.device)).reshape(T, E)
    masked = torch.where(score_mask, biased, torch.full_like(biased, float("-inf")))                    # L567-L574
    new_mask = _rank(masked) < K                                                                         # L575-L581
    scores = torch.where(new_mask, sig, torch.zeros_like(sig))
    score_sum = scores.sum(dim=-1, keepdim=True) + 1e-20
    scores = scores / score_sum * routed_scaling_factor                                                  # L582-L584
    # Output order: the fused kernel's documented order (descending biased score, lower index first); upstream's
    # reference orders by final weight (torch.topk(scores) L585-L588) and its test compares sorted values only.
    # The selected set is identical.
    onehot = _rank(masked).unsqueeze(1) == torch.arange(K, device=logits.device, dtype=torch.int32).reshape(1, K, 1)  # [T, K, E]
    experts = torch.arange(E, device=logits.device, dtype=torch.int32).reshape(1, 1, E)
    topk_indices = torch.where(onehot, experts, torch.zeros_like(experts)).sum(dim=-1)                  # [T, K]
    topk_values = torch.where(onehot, scores.unsqueeze(1), torch.zeros_like(scores.unsqueeze(1))).sum(dim=-1)
    return topk_values.to(torch.float32), topk_indices.to(torch.int32)                                   # L601
