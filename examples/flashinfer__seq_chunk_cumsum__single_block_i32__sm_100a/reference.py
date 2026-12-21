# Source: https://github.com/flashinfer-ai/flashinfer/blob/1b4d210d62d00f4cac7b57c99e41ca2a98ec2217/include/flashinfer/mamba/seq_chunk_cumsum.cuh
# output[s] = lower_bound_{i < num_logical_chunks}(seq_id[i] >= s), seq_id[i] = seq_idx[chunk_indices[i]*chunk_size + chunk_offsets[i]];
# for the sorted producer data this is the number of logical chunks with seq_id < s. output[num_seqs] = num_logical_chunks.
import torch


def reference(seq_idx, chunk_indices, chunk_offsets, chunk_size):
    num_seqs = 4
    seq_id = seq_idx[chunk_indices * chunk_size + chunk_offsets]                 # [num_logical_chunks]
    targets = torch.arange(num_seqs + 1, dtype=torch.int32, device=seq_idx.device)
    counts = (seq_id[None, :] < targets[:, None]).to(torch.int32).sum(dim=1)
    total = torch.ones_like(counts) * seq_id.shape[0]
    return torch.where(targets == num_seqs, total, counts).to(torch.int32)
