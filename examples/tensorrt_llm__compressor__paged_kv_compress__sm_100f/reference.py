# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/compressorKernels/compressorKernels.cu#L222-L656
"""DeepSeek-V4 indexer compressor, decode step (ratio 4, overlapping windows, fp32 state pages, one new token per request).
For request b with t = kv_len - 1: state_kv[t] = kv_score[b, :256], state_score[t] = kv_score[b, 256:] + ape[t % 4]
(written to page table[b, t // 64], row t % 64). When kv_len % 4 == 0, the compressed row is the per-element softmax over the
8 positions (previous window t-7..t-4 with columns 0:128, current window t-3..t with columns 128:256) of the scores, applied
to the kv state: out = sum_r softmax(score)_r * kv_r (bf16)."""
import torch

KV_LENS = [64, 65, 70, 72, 100, 101, 127, 128]   # the input's fixed kv_lens (shape_arrays)


def reference(kv_score, ape, paged_kv_state, paged_score_state, block_table_kv, block_table_score, page_size):
    kv_lens = KV_LENS
    NP, PS, SD = paged_kv_state.shape
    HD = SD // 2
    dev = paged_kv_state.device
    pages = torch.arange(NP, device=dev).reshape(NP, 1, 1)
    rows = torch.arange(PS, device=dev).reshape(1, PS, 1)
    kv, sc = paged_kv_state, paged_score_state
    for b, L in enumerate(kv_lens):
        t = L - 1
        new_kv = kv_score[b, :SD].float().reshape(1, 1, SD)
        new_sc = (kv_score[b, SD:].float() + ape[t % 4]).reshape(1, 1, SD)
        hit_kv = (pages == block_table_kv[b, t // page_size]) & (rows == t % page_size)
        hit_sc = (pages == block_table_score[b, t // page_size]) & (rows == t % page_size)
        kv = torch.where(hit_kv, new_kv, kv)
        sc = torch.where(hit_sc, new_sc, sc)
    outs = []
    for b, L in enumerate(kv_lens):
        if L % 4 != 0:
            continue
        t = L - 1
        k_rows, s_rows = [], []
        for p in range(t - 7, t + 1):
            col = slice(0, HD) if p <= t - 4 else slice(HD, SD)
            pk = torch.index_select(kv, 0, block_table_kv[b, p // page_size].reshape(1).long())
            ps = torch.index_select(sc, 0, block_table_score[b, p // page_size].reshape(1).long())
            k_rows.append(pk[0, p % page_size, col])
            s_rows.append(ps[0, p % page_size, col])
        k8 = torch.stack(k_rows)                    # [8, 128]
        s8 = torch.stack(s_rows)
        m = s8.amax(dim=0, keepdim=True)
        e = torch.exp(s8 - m)
        outs.append(((e * k8).sum(0) / e.sum(0)).to(torch.bfloat16))
    return kv, sc, torch.stack(outs)
