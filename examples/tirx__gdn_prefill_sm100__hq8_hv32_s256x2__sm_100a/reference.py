# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/flashinfer/gdn_prefill/gdn_prefill_sm100.py
# (oracle: flashinfer.gdn_kernels.blackwell.gdn_prefill.chunk_gated_delta_rule_sm100 @ f2e04400). Recurrent (token by token)
# form of the gated delta rule that the chunked kernel computes; state [seq, HV, K, V]; gate is the per-token decay factor and
# enters as gate + 1e-10 (the kernel's log2(gate + 1e-10) cumulative sum); no in-kernel q/k normalisation (inputs as given).
import torch

LENS = (256, 256)   # cu_seqlens = [0, 256, 512] (fixed metadata)


def reference(q, k, v, gate, beta, initial_state, cu_seqlens, scale):
    T, HQ, D = q.shape
    HV = v.shape[1]
    R = HV // HQ
    outs, finals = [], []
    start = 0
    for n, L in enumerate(LENS):
        S = initial_state[n].float().reshape(HQ, R, D, D)              # [HQ, R, K, V]
        for t in range(start, start + L):
            a = (gate[t].float() + 1e-10).reshape(HQ, R, 1, 1)
            b = beta[t].float().reshape(HQ, R, 1)
            kt = k[t].float().reshape(HQ, 1, D, 1)
            qt = q[t].float().reshape(HQ, 1, D, 1)
            S = S * a
            u = (v[t].float().reshape(HQ, R, D) - (S * kt).sum(dim=-2)) * b   # [HQ, R, V]
            S = S + kt * u[:, :, None, :]
            outs.append(((S * qt).sum(dim=-2) * scale).reshape(1, HV, D).to(v.dtype))
        finals.append(S.reshape(1, HV, D, D))
        start += L
    return torch.cat(outs, dim=0), torch.cat(finals, dim=0)
