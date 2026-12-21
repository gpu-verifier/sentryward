# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/csrc/flash_attn/src/flash_fwd_kernel.h
# LSEaccum follows the kernel's own definition: csrc/flash_attn/src/softmax.h at the same commit,
# normalize_softmax_lse (L170), L180: lse(mi) = ... row_max(mi) * softmax_scale + __logf(sum), sum = row_sum of exp2(scale_log2 * (s - row_max));
# csrc/flash_attn/flash_api.cpp set_params_fprop L138-139 passes softmax_scale and softmax_scale * M_LOG2E as two f32 parameters
# (scale_softmax, param +216; scale_log2, param +220). The sum == 0 / NaN guard of L180 never applies in ideal reals (sum >= 1).
"""Split-KV attention partials (non-causal, GQA): for split s over keys [s*n/4, (s+1)*n/4),
Oaccum[s] = (sum_k exp2(scale_log2 q.k) v_k) / sum_k exp2(scale_log2 q.k) (fp32),
LSEaccum[s] = scale_softmax * m + ln sum_k exp2(scale_log2 (q.k - m)), m = max_k q.k over the split.
Q (b, h, s_q, d), K/V (b, h_kv, s_k, d) bf16; query head h uses kv head h // 4.
"""
import torch


def reference(Q, K, V, scale_softmax, scale_log2):
    batch, heads, rows, dim = Q.shape
    kv_heads, columns = K.shape[1], K.shape[2]
    group = heads // kv_heads
    splits = 4
    q = Q.float().reshape(batch, kv_heads, group, rows, dim)
    outs, lses = [], []
    for s in range(splits):
        begin, end = s * columns // splits, (s + 1) * columns // splits
        k = K[:, :, begin:end, :].float().unsqueeze(2)
        v = V[:, :, begin:end, :].float().unsqueeze(2)
        scores = q @ k.transpose(-1, -2)
        weight = torch.exp2(scores * scale_log2)
        total = weight.sum(dim=-1, keepdim=True)
        outs.append(((weight @ v) / total).reshape(batch, heads, rows, dim))
        row_max = scores.amax(dim=-1, keepdim=True)
        row_sum = torch.exp2(scores * scale_log2 - row_max * scale_log2).sum(dim=-1, keepdim=True)
        lses.append((torch.log(row_sum) + scale_softmax * row_max).reshape(batch, heads, rows))
    return torch.stack(outs), torch.stack(lses)
