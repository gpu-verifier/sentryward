# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/tests/gdn/reference_delta_rule.py
# (delta_rule L255-L333: state [H, K, V]; S = alpha * S; old_v = k S; new_v = beta v + (1 - beta) old_v;
# S = S - k old_v^T + k new_v^T; o = scale * q S), with an initial state (chunk_gated_delta_rule_sm100 initial_state /
# output_state (num_seqs, HO, DK, DK)). Sequences: cu_seqlens [0, 512, 1024].
import torch

CU = (0, 512, 1024)


def reference(q, k, v, gate, beta, state_in, scale):
    outs, finals = [], []
    for s in range(len(CU) - 1):
        S = state_in[s].float()                                   # [H, K, V]
        for t in range(CU[s], CU[s + 1]):
            a = gate[t].float()[:, None, None]
            b = beta[t].float()[:, None]
            kt, vt, qt = k[t].float(), v[t].float(), q[t].float()
            S = a * S
            old_v = torch.matmul(kt[:, None, :], S)[:, 0, :]       # [H, V]
            S = S + kt[:, :, None] * (b * (vt - old_v))[:, None, :]
            outs.append(scale * torch.matmul(qt[:, None, :], S)[:, 0, :])
        finals.append(S)
    return torch.stack(outs, dim=0).to(torch.bfloat16), torch.stack(finals, dim=0)
