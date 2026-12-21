"""2:4 structured-sparse GEMM C = A_dense @ B^T, A given as (compressed values, metadata bytes E).

Source: https://github.com/NVIDIA/cutlass/blob/af951046cd9cac9301d8e3e90863fd8d7edc9fa9/examples/python/CuTeDSL/cute/blackwell/kernel/sparse_gemm/sparse_gemm_persistent.py
(run(): ref = einsum("mkl,nkl->mnl", a_dense.float(), b.float()).to(f16)) and helpers/sparse_utils.py:
  - chunk metadata nibble: bits[1:0] = slot of stored entry 0, bits[3:2] = slot of stored entry 1 (_encode_chunk_metadata);
    two chunks (8 logical K) per byte, chunk 1 in the high nibble;
  - fp16_e_meta_reorder: byte (m, kb) at (m%8)*16 + ((m//8)%2)*2 + ((m//16)%8)*256 + (m//128)*2048
                                      + kb%2 + ((kb//2)%2)*128 + ((kb//4)%4)*4 + (kb//16)*16*M.
Decoder follows the corpus reference of cutlass__sparse-gemm-f16__sm_100a (same hardware metadata layout).
"""
import torch


def _metadata_indices(E, rows, chunks):
    m = torch.arange(rows, device=E.device).reshape(rows, 1)
    kb = (torch.arange(chunks, device=E.device) // 2).reshape(1, chunks)      # metadata byte of each chunk
    offset = ((m % 8) * 16 + ((m // 8) % 2) * 2 + ((m // 16) % 8) * 256 + (m // 128) * 2048
              + kb % 2 + ((kb // 2) % 2) * 128 + ((kb // 4) % 4) * 4 + (kb // 16) * (16 * rows))
    high = (torch.arange(chunks, device=E.device) % 2 == 1).reshape(1, chunks)
    byte = E[offset]
    nibble = torch.where(high, byte >> 4, byte & 15)
    return nibble & 3, (nibble >> 2) & 3


def sparse_a(values, E):
    rows = values.shape[0]
    chunks = values.shape[1] // 2
    first, second = _metadata_indices(E, rows, chunks)
    stored = values.reshape(rows, chunks, 2)
    slot = torch.arange(4, device=values.device).reshape(1, 1, 4)
    dense = (torch.where(first.unsqueeze(-1) == slot, stored[:, :, 0:1], 0.0)
             + torch.where(second.unsqueeze(-1) == slot, stored[:, :, 1:2], 0.0))
    return dense.reshape(rows, chunks * 4)


def reference(A, E, B):
    a = sparse_a(A.float(), E)
    return (a @ B.float().T).to(torch.float16)
