# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_nsa/example_tilelang_nsa_decode.py (native_sparse_attention decode L25-L128; naive_nsa_simple_inference in examples/deepseek_nsa/reference.py)
"""NSA selected-block decode: B 2, one query token, HQ 16, H 1, D 16, SEQ_LEN 64, S 1, block 32, scale 1/sqrt(16).
o[b,hq] = softmax over the keys of the selected blocks (every selected index >= 0 is used; no causal mask in decode),
weights exp2(scale_log2 * q.k), scale_log2 = f32(0.25 * 1.44269504) = 0x3EB8AA3B."""
import torch


def reference(Q, K, V, BlockIndices, scale_log2):
    # gather form: the selected blocks' keys (block b covers keys 32 b .. 32 b + 31), blocks with b < 0 skipped
    B, T = K.shape[0], K.shape[1]
    bs = 32
    blk = BlockIndices[:, 0, 0, :].long()                                   # [B, S]
    S = blk.shape[1]
    p = (blk.unsqueeze(-1) * bs + torch.arange(bs, device=Q.device).view(1, 1, bs)).reshape(B, S * bs)
    ok = (blk >= 0).unsqueeze(-1).repeat(1, 1, bs).reshape(B, 1, S * bs) if S > 1 else (blk >= 0).view(B, 1, 1)
    bi = torch.arange(B, device=Q.device).view(B, 1)
    pc = torch.clamp(p, 0, T - 1)
    k = K.float()[:, :, 0, :][bi, pc]                                       # [B, S*32, D]
    v = V.float()[:, :, 0, :][bi, pc]
    s = (Q.float()[:, 0, :, :] @ k.transpose(1, 2)) * scale_log2            # [B, HQ, S*32]
    w = torch.where(ok, torch.exp2(s), torch.zeros_like(s))
    return ((w @ v) / w.sum(dim=-1, keepdim=True)).unsqueeze(1).to(torch.float16)
