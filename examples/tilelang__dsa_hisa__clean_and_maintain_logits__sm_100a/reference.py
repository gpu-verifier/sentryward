# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/dsa_hisa/clean_and_maintain_logits.py (clean_and_maintain_logits_ L1-L25, ref_clean_and_maintain_logits)
"""In-place mask of Logits [128, 4096] f32: entries outside [ks, ke) become -inf, entries ks and ke - 1 become +inf,
others unchanged (upstream ref_clean_and_maintain_logits, written with where instead of index_put)."""
import torch


def reference(Logits, CuSeqLenKS, CuSeqLenKE):
    n = torch.arange(Logits.shape[1], device=Logits.device).view(1, -1)
    ks = CuSeqLenKS.long().view(-1, 1)
    ke = CuSeqLenKE.long().view(-1, 1)
    out = torch.where((n < ks) | (n >= ke), float("-inf"), Logits)
    edge = (n == ks) | (n == torch.clamp(ke - 1, min=0))
    return torch.where(edge, float("inf"), out)
