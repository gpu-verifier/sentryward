# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/topk.cuh
"""flashinfer.sampling.top_k_renorm_probs (RadixTopKRenormProb): pivot = k-th largest probability of the row; keep every
p >= pivot (ties kept) and divide by their sum; zero elsewhere. p_i >= pivot iff fewer than k entries of the row are
strictly larger than p_i, which the reference counts directly."""
import torch


def reference(probs, top_k):
    p = probs
    larger = (p.unsqueeze(1) > p.unsqueeze(2)).to(torch.int32).sum(dim=-1)   # [r, i] = #{j : p_j > p_i}
    keep = larger < top_k
    kept = torch.where(keep, p, 0.0)
    return kept / kept.sum(dim=-1, keepdim=True)
