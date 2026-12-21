# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/ngram_embedding_kernels.cu (ComputeNGramIdsKernel,
#         adapted from SGLang ngram_embedding.cuh)
"""LongCat-Flash n-gram ids. For request r, token offset o (token i = qsl[r] + o, o < qsl[r+1] - qsl[r]) and embedder (n, k):
idx = row[r] * W + cs[r] + o; id = sum over j = 0 .. n+1, stopping at the first j with idx - j < row[r] * W or table[idx - j] < 0,
of (table[idx - j] * w[n, k, j]) % mod[n, k]; out[i, n*K + k] = id % mod[n, k] + sizes[n*K + k].
Rows i that no request covers keep their contents."""
import torch


def _mod(a, m):
    # a % m for a >= 0, m >= 1
    return a - torch.floor_divide(a, m) * m


def reference(ne_weights, ne_mods, exclusive_sizes, qsl, table, row_indices, column_starts, n_gram_ids, ne_n, ne_k):
    b, w = table.shape
    t = n_gram_ids.shape[0]
    flat = table.reshape(-1).to(torch.int64)
    tok = torch.arange(t, device=table.device)
    out = n_gram_ids
    q = qsl.to(torch.int64)
    for r in range(b):
        start = q[r]
        live = (tok >= start) & (tok < q[r + 1])                   # [T]
        base = row_indices[r] * w
        idx = base + column_starts[r].to(torch.int64) + (tok - start)
        cols = []
        for n in range(ne_n - 1):
            for k in range(ne_k):
                mod = ne_mods[n, k].to(torch.int64)
                acc = torch.zeros_like(idx)
                ok = torch.ones_like(live)
                for j in range(n + 2):
                    pos = idx - j
                    inside = pos >= base
                    value = flat[torch.clamp(pos, 0, flat.shape[0] - 1)]
                    ok = ok & inside & (value >= 0)
                    term = _mod(torch.clamp(value, min=0) * ne_weights[n, k, j].to(torch.int64), mod)
                    acc = acc + torch.where(ok, term, torch.zeros_like(term))
                cols.append(_mod(acc, mod) + exclusive_sizes[n * ne_k + k].to(torch.int64))
        ids = torch.stack(cols, dim=-1).to(torch.int32)            # [T, NE]
        out = torch.where(live.unsqueeze(-1), ids, out)
    return out
