# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/selectiveScan/chunkstate.h#L55-L380
# Mamba2 SSD _chunk_state_fwd: states = sum_t B_t * exp(dA_last - dA_t) * dt_t * x_t (per chunk, head).
"""chunk_state for one chunk: St [1, H, N, P] in fp32; the decayed B is rounded to bf16 as the kernel's MMA operand."""
import torch

H, P, G, NS = 128, 64, 8, 128


def reference(dc, dA, xBC):
    L = xBC.shape[0]
    x = xBC[:, :H * P].float().reshape(L, H, P)
    b = xBC[:, H * P:H * P + G * NS].float().reshape(L, G, 1, NS)
    da = dA.reshape(H, L).float()
    w = torch.exp(da[:, L - 1:L] - da) * dc.reshape(H, L).float()                       # [H, L]
    bw = (b * w.t().reshape(L, G, H // G, 1)).reshape(L, H, NS).to(torch.bfloat16).float()   # [L, H, N], head h in group h // 16
    st = torch.matmul(bw.permute(1, 2, 0), x.permute(1, 0, 2))                           # [H, N, P]
    return st.reshape(1, H, NS, P)
