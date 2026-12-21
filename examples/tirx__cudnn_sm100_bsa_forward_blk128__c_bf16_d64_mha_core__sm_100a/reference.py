# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/cudnn/bsa/block_sparse_attention_forward_sm100_blk128.py
# (_oracle; port of cuDNN Frontend SM100 blk128 block-sparse attention forward @ aded990). The oracle concatenates the selected KV
# blocks (a block listed twice is counted twice); here that is written as a per-key multiplicity m_p = #{j : block_index[.., j] ==
# p // 128}, restricted to p % 128 < block_sizes[p // 128]: out = sum_p m_p e^{s_p} v_p / sum_p m_p e^{s_p}, lse = log sum_p m_p e^{s_p}.
import torch

SCALE = 64 ** -0.5


def reference(q, k, v, block_index, block_sizes):
    B, H, SQ, D = q.shape
    SKV = k.shape[2]
    QB, NB = block_index.shape[2], block_index.shape[3]
    pos = torch.arange(SKV, device=q.device)
    blk = pos // 128
    size_of_key = torch.index_select(block_sizes, 0, blk)                          # [SKV]
    in_block = (pos - blk * 128) < size_of_key
    outs, lses = [], []
    for i in range(QB):
        qs = q[:, :, i * 128:min((i + 1) * 128, SQ)].float()                       # [B, H, n, D]
        sel = block_index[:, :, i, :]                                               # [B, H, NB]
        mult = (sel[..., None] == blk.reshape(1, 1, 1, SKV)).float().sum(dim=2)    # [B, H, SKV]
        mult = torch.where(in_block.reshape(1, 1, SKV), mult, 0.0)
        s = (qs @ k.float().transpose(-1, -2)) * SCALE                              # [B, H, n, SKV]
        live = mult[:, :, None, :] > 0
        mx = torch.where(live, s, -float("inf")).amax(dim=-1, keepdim=True)
        w = mult[:, :, None, :] * torch.exp(s - mx)
        den = w.sum(dim=-1, keepdim=True)
        outs.append(((w @ v.float()) / den).to(q.dtype))
        lses.append((torch.log(den) + mx).squeeze(-1))
    return torch.cat(outs, dim=2), torch.cat(lses, dim=2)
