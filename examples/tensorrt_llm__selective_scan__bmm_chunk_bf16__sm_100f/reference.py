# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/selectiveScan/bmmchunk.h#L55-L370
# Mamba2 SSD _bmm_chunk_fwd (C^T B per chunk and group), as invoked by invokeChunkScan (selectiveScan.cu L340-L440).
"""bmm_chunk: CB[c, g, i, j] = sum_n C[t_i, g, n] B[t_j, g, n] for tokens of chunk c, stored as bf16."""
import torch

H, P, G, NS, Q = 128, 64, 8, 128, 256


def reference(xBC):
    L = xBC.shape[0]
    b = xBC[:, H * P:H * P + G * NS].float().reshape(L, G, NS)
    c = xBC[:, H * P + G * NS:].float().reshape(L, G, NS)
    cb = torch.matmul(c.permute(1, 0, 2), b.permute(1, 2, 0))        # [G, L, L]
    return cb.reshape(1, G, Q, Q).to(torch.bfloat16)
