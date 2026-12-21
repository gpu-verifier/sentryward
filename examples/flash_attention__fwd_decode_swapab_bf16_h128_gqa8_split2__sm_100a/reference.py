# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_fwd_decode_sm100.py
"""Split-KV decode partials (GQA 8, 2 splits over 8192 keys): per split s, O_partial[s] = softmax-normalized partial
attention output (fp32), LSE_partial[s] = ln sum_k exp(scale q.k) over the split. Q (b, h, 1, d), K/V (b, h_kv, s_k, d);
query head h uses kv head h // 8. Same form as the corpus attention(..., splits) helper.
"""
import torch


def reference(Q, K, V, scale_log2):
    batch, heads, rows, dim = Q.shape
    kv_heads, columns = K.shape[1], K.shape[2]
    group = heads // kv_heads
    splits = 2
    q = Q.float().reshape(batch, kv_heads, group, rows, dim)
    outs, lses = [], []
    for s in range(splits):
        begin, end = s * columns // splits, (s + 1) * columns // splits
        k = K[:, :, begin:end, :].float().unsqueeze(2)
        v = V[:, :, begin:end, :].float().unsqueeze(2)
        weight = torch.exp2((q @ k.transpose(-1, -2)) * scale_log2)
        total = weight.sum(dim=-1, keepdim=True)
        outs.append(((weight @ v) / total).reshape(batch, heads, dim))
        lses.append(torch.log(total).reshape(batch, heads))
    return torch.stack(outs), torch.stack(lses)
