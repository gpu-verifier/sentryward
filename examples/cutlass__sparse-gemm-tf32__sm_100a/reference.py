"""CUTLASS SM100 1:2 structured-sparse tf32 GEMM, D = alpha * A @ B^T with A given as (A.compressed, E.metadata).

Sources (CUTLASS af951046cd9cac9301d8e3e90863fd8d7edc9fa9):
  include/cutlass/gemm/kernel/sm100_sparse_gemm_tma_warpspecialized.hpp
  include/cutlass/gemm/collective/builders/sm1xx_sparse_config.inl: TF32 chunk = 2 logical / 1 stored element, 4 metadata
    bits per chunk, E sparse_elem<4, uint8_t> (4 logical K per byte), TensorEAtom_MMA_TF32
    ((8,2,8),(8,2,4)):((64,8,1024),(1,512,16)) in logical units; fill_layoutE: atoms along M (stride cosize), then K.
  include/cutlass/transform/kernel/sm90_sparse_gemm_compressor.hpp: MetadataOneChunk1to2: slot 0 -> 0b0100, slot 1 -> 0b1110
    (the two 2-bit half-word indices of the stored element), chunk c of a byte in bits [4c+3:4c].
Kernel: cutlass3x_sm100_sptensorop_tf32spgemm_f32_f32_f32_void_f32_128x128x32_4x4x1_0_tnt_align8_1sm, alpha = 1, C void.
The stored element is placed at slot = (low 2-bit index) / 2, which is the slot for both valid encodings.
"""
import torch


def _metadata_slot(E, rows, chunks):
    m = torch.arange(rows, device=E.device).reshape(rows, 1)
    k = torch.arange(chunks, device=E.device).reshape(1, chunks) * 2   # first logical K of each 2-element chunk
    mi, ki = m % 128, k % 64
    byte = ki // 4
    inner = ((mi % 8) * 16 + ((mi // 8) % 2) * 2 + (mi // 16) * 256
             + byte % 2 + ((byte // 2) % 2) * 128 + (byte // 4) * 4)
    offset = inner + (m // 128) * (128 * 64 // 4) + (k // 64) * (((rows + 127) // 128 * 128) * 64 // 4)
    b = E[offset].to(torch.int32)
    nibble = torch.where((k // 2) % 2 == 1, b // 16, b % 16)
    return (nibble % 4) // 2


def reference(A, E, B):
    rows, chunks = A.shape
    slot = _metadata_slot(E, rows, chunks).unsqueeze(-1)
    pos = torch.arange(2, device=A.device).reshape(1, 1, 2)
    dense = torch.where(slot == pos, A.float().unsqueeze(-1), 0.0).reshape(rows, chunks * 2)
    return dense @ B.float().T
