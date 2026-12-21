# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/attention/msa_kv_update.py
# (MsaKvUpdate.reference, statement for statement; cumsum written as running sums, div(floor) as floor_divide on nonnegative values)
import torch


def reference(kv_lens, staged, qo, q_batch_row, q_intra, block_table, page):
    batch = kv_lens.shape[0]
    kv_true = torch.minimum(kv_lens, staged)
    acc = [torch.zeros_like(kv_true[0])]
    for b in range(batch):
        acc.append(acc[-1] + kv_true[b])
    cu_kv = torch.stack(acc)
    qbr = q_batch_row.long()
    pos = kv_true[qbr] - qo[qbr] + q_intra
    pos_slot = pos.clamp_min(0)
    block_col = torch.floor_divide(pos_slot, page).clamp(max=int(block_table.shape[1]) - 1)
    slots = block_table[qbr, block_col.long()] * page + torch.remainder(pos_slot, page)
    n_valid = torch.floor_divide((pos + 1).clamp_min(0) + (page - 1), page)
    return kv_true, cu_kv, slots, n_valid
