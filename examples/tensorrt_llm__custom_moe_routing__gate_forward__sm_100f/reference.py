# Source (pinned NVIDIA/TensorRT-LLM bfc62e8e33436c4846ce0787d63aef964ad322d5):
#   tensorrt_llm/_torch/moe/fused_moe/routing.py L764-L785 (DeepSeekV4MoeRoutingMethod._apply_pytorch, "FP32 reference
#     for CPU and unsupported native-gate shapes", non-hash branch)
#   tests/unittest/_torch/moe/kernels/serial/test_moe_gate.py L29-L77 (pytorch_gate_forward), L84-L133 (non-hash test:
#     torch.equal on indices, allclose on weights)
"""DeepSeek-V4 non-hash routed gate (torch.ops.trtllm.gate_forward, is_hash=False), per token (fp32):
    scores  = sqrt(softplus(logits))          (F.softplus, beta 1, threshold 20: x if x > 20 else log1p(exp(x)))
    indices = torch.topk(scores + bias, k=6).indices     (sorted=True: descending biased score)
    weights = scores.gather(indices); weights = weights / (sum + 1e-20) * route_scale
Output order = upstream's: descending biased score (the test compares indices densely with torch.equal). torch.topk
leaves the order among equal values unspecified; ties are resolved lowest index first (stable descending sort).
Written with pairwise ranks.
"""
import torch


def _rank(v):
    """Position of each element of the last axis in a stable descending sort."""
    n = v.shape[-1]
    idx = torch.arange(n, device=v.device)
    a = v.unsqueeze(-1)
    b = v.unsqueeze(-2)
    before = (b > a) | ((b == a) & (idx.reshape(1, n) < idx.reshape(n, 1)))
    return before.to(torch.int32).sum(dim=-1)


def reference(logits, e_score_correction_bias, route_scale):
    T, E = logits.shape
    K = 6                                                                   # kTOPK (customMoeRoutingKernels.cu L313)
    x = logits.float()
    softplus = torch.where(x > 20.0, x, torch.log(1.0 + torch.exp(x)))     # F.softplus default threshold 20
    scores = torch.sqrt(softplus)
    biased = scores + e_score_correction_bias.float().unsqueeze(0)
    onehot = _rank(biased).unsqueeze(1) == torch.arange(K, device=x.device, dtype=torch.int32).reshape(1, K, 1)  # [T,K,E]
    experts = torch.arange(E, device=x.device, dtype=torch.int32).reshape(1, 1, E)
    indices = torch.where(onehot, experts, torch.zeros_like(experts)).sum(dim=-1)                    # [T, K]
    weights = torch.where(onehot, scores.unsqueeze(1), torch.zeros_like(scores.unsqueeze(1))).sum(dim=-1)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * route_scale
    return weights.to(torch.float32), indices.to(torch.int32)
