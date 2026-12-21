# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashmla/sparse_prefill_head128_phase1.py (same oracle as head64: _reference_sparse_prefill)
# (_reference_sparse_prefill, L188-L223: per query row, softmax over the topk gathered tokens with the attention sink in the
# denominator of out only; max_logits = max(q.k) * sm_scale; lse = max + log(sum) without the sink). Scores in log2 units with
# the kernel's sm_scale * log2(e) constant (exp2, as the kernel does); the running maximum cancels in exact arithmetic.
# indices are declared bounded [0, s_kv) (randint upstream), so every token is valid.
import math
import torch

SM_SCALE_LOG2 = float(torch.tensor((1.0 / math.sqrt(512)) * math.log2(math.e), dtype=torch.float32))
LN2 = float(torch.tensor(math.log(2.0), dtype=torch.float32))
LOG2E = float(torch.tensor(math.log2(math.e), dtype=torch.float32))


def reference(Q, KV, indices, attn_sink):
    s_q, h_q, d = Q.shape
    s_kv = KV.shape[0]
    topk = indices.shape[-1]
    idx = indices.reshape(s_q, topk)
    valid = (idx >= 0) & (idx < s_kv)
    rows = torch.where(valid, idx, 0).reshape(-1).long()
    gathered = KV.index_select(0, rows).reshape(s_q, topk, d).float()
    score = (Q.float() @ gathered.transpose(-1, -2)) * SM_SCALE_LOG2                 # [s_q, h_q, topk]
    masked = torch.where(valid.unsqueeze(1), score, float("-inf"))
    max_logits = masked.amax(dim=-1) * LN2
    weight = torch.where(valid.unsqueeze(1), torch.exp2(score), 0.0)
    total = weight.sum(dim=-1)                                                       # [s_q, h_q]
    sink = torch.exp2(attn_sink.float() * LOG2E).unsqueeze(0)                         # [1, h_q]
    out = (weight @ gathered) / (total + sink).unsqueeze(-1)
    lse = torch.where(total == 0.0, float("inf"), torch.log(total))
    return out.to(torch.bfloat16), max_logits, lse
