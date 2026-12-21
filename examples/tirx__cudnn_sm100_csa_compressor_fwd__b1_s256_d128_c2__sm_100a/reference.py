# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/cudnn/csa/compressor_fwd_sm100.py
# (port of cuDNN Frontend python/cudnn/csa/compressor/compressor_sm100.py::_compressor_fwd_kernel @ aded990).
# One sequence of S tokens, ratio 4, coff 2: compressed block j attends over an 8-row window. Rows k < 4 are the previous
# block's tokens 4(j-1)+k in the first head_dim columns (absent for j = 0: score -inf, value 0, i.e. weight 0), rows
# k >= 4 are the block's own tokens 4j+k-4 in the second head_dim columns. s = score + ape[k % 4];
# out = bf16(sum softmax(s) * kv).
import torch


def _softmax_mix(s, v):
    m = s.amax(dim=1, keepdim=True)
    e = torch.exp(s - m)
    return (e * v).sum(dim=1) / e.sum(dim=1)


def reference(kv, score, ape, cu_seqlens, cu_seqlens_comp):
    # cu_seqlens = [0, S], cu_seqlens_comp = [0, S // 4] (one sequence; fixed metadata)
    S, W = kv.shape
    D = W // 2
    nb = S // 4
    sc = score.float().reshape(nb, 4, W)
    v = kv.float().reshape(nb, 4, W)
    ap = ape.float().reshape(4, W)
    own_s, own_v = sc[:, :, D:] + ap[:, D:], v[:, :, D:]
    prev_s, prev_v = sc[:-1, :, :D] + ap[:, :D], v[:-1, :, :D]
    first = _softmax_mix(own_s[:1], own_v[:1])
    rest = _softmax_mix(torch.cat((prev_s, own_s[1:]), dim=1), torch.cat((prev_v, own_v[1:]), dim=1))
    return torch.cat((first, rest), dim=0).to(torch.bfloat16)
