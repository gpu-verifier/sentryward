# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/fusedDiTQKNormRopeKernel.cu
"""TRT-LLM fused DiT QK RMSNorm + RoPE (interleaved), in place on packed qkv [T, (Hq + Hk + Hv) * D].

Per q/k head row x (fp32): r = rsqrt(sum(x^2) / D + eps); x = x * (r * w), w = text-stream weight for tokens < num_txt,
else image-stream weight; then pairs (x, y) = (x[2i], x[2i+1]) -> (x cos[2i] - y sin[2i], y cos[2i+1] + x sin[2i+1]).
"""
import torch


def _norm_rope(x, w_txt, w_img, cos, sin, num_txt, eps):
    # x [T, H, D] fp32; cos/sin [T, D]
    T, H, D = x.shape
    r = torch.rsqrt((x * x).sum(dim=-1, keepdim=True) / D + eps)
    w_t = w_txt.float().reshape(1, 1, D)
    w_i = w_img.float().reshape(1, 1, D)
    y = torch.cat([x[:num_txt] * (r[:num_txt] * w_t), x[num_txt:] * (r[num_txt:] * w_i)], dim=0)
    e = y[..., 0::2]
    o = y[..., 1::2]
    c0, c1 = cos[:, 0::2].unsqueeze(1), cos[:, 1::2].unsqueeze(1)
    s0, s1 = sin[:, 0::2].unsqueeze(1), sin[:, 1::2].unsqueeze(1)
    ne = e * c0 + (-o) * s0
    no = o * c1 + e * s1
    return torch.stack([ne, no], dim=-1).reshape(T, H, D)


def reference(qkv, q_weight, k_weight, q_add_weight, k_add_weight, cos_emb, sin_emb, num_heads, num_txt, eps):
    T = qkv.shape[0]
    D = cos_emb.shape[1]
    x = qkv.reshape(T, 3 * num_heads, D)
    q = _norm_rope(x[:, :num_heads].float(), q_add_weight, q_weight, cos_emb, sin_emb, num_txt, eps)
    k = _norm_rope(x[:, num_heads:2 * num_heads].float(), k_add_weight, k_weight, cos_emb, sin_emb, num_txt, eps)
    out = torch.cat([q.to(qkv.dtype), k.to(qkv.dtype), x[:, 2 * num_heads:]], dim=1)
    return out.reshape(T, 3 * num_heads * D)
