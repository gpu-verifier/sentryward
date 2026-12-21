# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/
#   tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/attention/m3_select_long.py
#   (M3SelectLong contract L24-L42, ordering note L79-L83, reference L100-L143);
#   cpp/tensorrt_llm/kernels/minimaxM3/selectLong.h L30-L37 (same contract: ties to the smaller block, forced -inf picks
#   emitted as -1, ascending ids with -1 tail).
"""minimax_m3_select_long: per (query, KV head) the top-16 blocks of the forced scores, written as ascending block ids
with a -1 tail. Port of upstream's M3SelectLong.reference: valid = clamp(n_valid[q], 0, num_blocks), local_start =
max(n_valid[q] - local_blocks, 0); blocks >= local_start score 1e29 (local), else blocks < init_blocks score 1e30;
key = the score's bits if negative else ~bits & 0x7fffffff (smaller key = larger score; NaN above +inf); the picks
are the 16 smallest (key, block) pairs among the valid blocks, minus those whose key is -inf's (0xff800000).
topk / sort are written as pairwise rank counts; (key, block) pairs are distinct, so the
ranks are exact. Ties: upstream defines them (smaller block first); the output order is upstream's (ascending ids).
"""
import torch

TOPK = 16
INIT_SCORE = 1.0e30
LOCAL_SCORE = 1.0e29
BIG = torch.iinfo(torch.int64).max


def reference(scores, n_valid_blocks, init_blocks, local_blocks):
    H, NB, TQ = scores.shape
    dev = scores.device
    blocks = torch.arange(NB, device=dev, dtype=torch.int64)
    raw = n_valid_blocks[:TQ].to(torch.int64)
    valid = torch.clamp(raw, min=0, max=NB)
    local_start = torch.clamp(raw - local_blocks, min=0)
    in_row = blocks.view(1, NB) < valid.view(TQ, 1)                                 # [TQ, NB]
    heads = []
    for h in range(H):
        forced = scores[h].t()                                                       # [TQ, NB]
        forced = torch.where(blocks.view(1, NB) < init_blocks, INIT_SCORE, forced)
        forced = torch.where(blocks.view(1, NB) >= local_start.view(TQ, 1), LOCAL_SCORE, forced)
        bits = forced.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        key = torch.where(bits >= 0x80000000, bits, 0x7FFFFFFF - bits)              # (~bits) & 0x7fffffff for bits < 2^31
        packed = torch.where(in_row, key * 65536 + blocks.view(1, NB), BIG)          # (key << 16) | block
        rank = (packed.unsqueeze(1) < packed.unsqueeze(2)).to(torch.int64).sum(dim=2)  # [TQ, b]: #{b' : packed_b' < packed_b}
        picked = in_row & (rank < TOPK) & (key != 0xFF800000)
        before = (blocks.view(NB, 1) > blocks.view(1, NB))                           # [b, b']: b' < b
        slot = (picked.unsqueeze(1) & before.unsqueeze(0)).to(torch.int64).sum(dim=2)   # picked ids below b
        count = picked.to(torch.int64).sum(dim=1)                                    # [TQ]
        p = torch.arange(TOPK, device=dev, dtype=torch.int64)
        hit = picked.unsqueeze(1) & (slot.unsqueeze(1) == p.view(1, TOPK, 1))        # [TQ, 16, NB]
        ids = torch.where(hit, blocks.view(1, 1, NB), 0).sum(dim=2)
        heads.append(torch.where(count.view(TQ, 1) > p.view(1, TOPK), ids, -1))
    return torch.stack(heads, dim=1).to(torch.int32)                                 # [TQ, H, 16]
