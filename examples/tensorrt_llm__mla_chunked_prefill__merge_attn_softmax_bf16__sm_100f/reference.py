# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/mlaChunkedPrefill.cu#L169-L280
"""TRT-LLM chunked-prefill MLA attention merge (softmax stats = (row max, row sum), merge_op 1 for every request):
m = max(m_pre, m_cur); w_pre = sum_pre * exp(m_pre - m); w_cur = sum_cur * exp(m_cur - m);
merged = (pre * w_pre + cur * w_cur) / (w_pre + w_cur) (bf16), merged stats = (m, w_pre + w_cur)."""
import torch


def reference(merged_attn, softmax_stats, curr_attn, curr_softmax_stats):
    mp, sp = softmax_stats[..., 0], softmax_stats[..., 1]
    mc, sc = curr_softmax_stats[..., 0], curr_softmax_stats[..., 1]
    m = torch.maximum(mp, mc)
    wp = sp * torch.exp(mp - m)
    wc = sc * torch.exp(mc - m)
    s = wp + wc
    out = (merged_attn.float() * wp.unsqueeze(-1) + curr_attn.float() * wc.unsqueeze(-1)) / s.unsqueeze(-1)
    return out.to(torch.bfloat16), torch.stack([m, s], dim=-1)
