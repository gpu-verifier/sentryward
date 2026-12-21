# Source: https://github.com/vllm-project/vllm/blob/0e3c8dbdae9d55149b0fba4e6c1014b4b08c9c73/csrc/moe/permute_unpermute_kernels/moe_permute_unpermute_kernel.cu#L67-L101
"""vLLM moe_prepare_scatter expert offsets and inverse permutation:
expert_first_token_offset[e] = #{i : sorted_experts[i] < e} for e = 0..num_experts (findTotalEltsLessThanTarget, a binary search
over the ascending CUB-sorted expert ids; on sorted input it equals this count);
inverse[sorted_rows[i]] = i (sorted_rows is the permutation produced by the sort), written as inverse[j] = sum_i i * [sorted_rows[i] == j]."""
import torch


def reference(permuted_experts_id, sorted_row_idx):
    n = 129
    e = torch.arange(n, device=permuted_experts_id.device, dtype=torch.int32)
    offsets = (permuted_experts_id[None, :] < e[:, None]).to(torch.int64).sum(dim=-1)
    rows = sorted_row_idx.shape[0]
    i = torch.arange(rows, device=sorted_row_idx.device, dtype=torch.int32)
    inverse = torch.where(sorted_row_idx[None, :] == i[:, None], i[None, :], 0).sum(dim=-1).to(torch.int32)
    return offsets, inverse
