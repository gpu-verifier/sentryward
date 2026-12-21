# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/selectiveScan/chunkcumsum.h#L53-L257
# Mamba2 SSD _chunk_cumsum_fwd: dt = softplus(dt + dt_bias) (TRT-LLM threshold 32), dA_cumsum = cumsum(A * dt) within the chunk.
"""chunk_cumsum: outputs dc [1, H, Q] and dA [1, H, Q] for one 256-token chunk."""
import torch

H = 128


def reference(zxbcdt, dt_bias, A):
    L = zxbcdt.shape[0]
    dt = zxbcdt[:, -((H + 7) // 8 * 8):][:, :H].float() + dt_bias.float()[None, :]     # [L, H]
    sp = torch.where(dt > 32.0, dt, torch.log(1.0 + torch.exp(dt)))
    dc = sp.t()                                                                           # [H, L]
    s = torch.arange(L, device=zxbcdt.device)
    tri = (s[:, None] <= s[None, :]).float()                                              # tri[s, t] = s <= t
    dA = (dc @ tri) * A.float()[:, None]
    return dc.reshape(1, H, L), dA.reshape(1, H, L)
