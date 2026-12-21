# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/vllm/model_executor/layers/indexer_topk.py#L402-L445
# (SparseIndexerTopk.forward_prefill contract) and csrc/attention/dsa/topk/top_k_per_row.cu (topKPerRowPrefill)
"""vLLM DSA indexer prefill top-k: row r selects over logits[r, start:end] and writes the indices relative to the row start of
its topK largest values (int32, -1 fill for rows shorter than topK). Upstream fixes only the selected set; this reference lists it
in one fixed order: position p holds the column of rank p (descending value, ties to the lower column)."""
import torch


def reference(logits, row_starts, row_ends):
    x = logits.float()
    rows, cols = x.shape
    k = 2048
    col = torch.arange(cols, device=x.device)
    valid = (col[None, :] >= row_starts[:, None]) & (col[None, :] < row_ends[:, None])
    xi, xj = x[:, :, None], x[:, None, :]
    before = (xj > xi) | ((xj == xi) & (col[None, None, :] < col[None, :, None]))
    rank = (before & valid[:, None, :]).to(torch.int32).sum(dim=-1)
    p = torch.arange(k, device=x.device)
    hit = valid[:, None, :] & (rank[:, None, :] == p[None, :, None])
    rel = col[None, :] - row_starts[:, None]
    picked = torch.where(hit, rel[:, None, :], 0).sum(dim=-1)
    present = hit.to(torch.int32).sum(dim=-1) > 0
    return torch.where(present, picked, -1).to(torch.int32)
