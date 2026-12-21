# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/flash_bwd_postprocess.py
# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/flash_attn/cute/bwd_accum_tile.py#L35-L47
"""Backward postprocess: dQ = bf16(scale * dQaccum), reading each 128 x 128 fp32 tile in the order the SM100 2-CTA
backward stores it (AccumTileOrder.TMEM_FRAG_2CTA): offset(r, c) = 4*(r%64) + 8192*(r//64) + (c%4) + 512*((c%64)//4)
+ 256*(c//64) for hdim 128. dq_accum (b, h, s*d) fp32 -> dq (b, s, h, d) bf16.
"""
import torch


def reference(dq_accum, scale):
    b, h, sd = dq_accum.shape
    d, tile = 128, 128
    s = sd // d
    r = torch.arange(tile, device=dq_accum.device).reshape(tile, 1)
    col = torch.arange(d, device=dq_accum.device).reshape(1, d)
    off = 4 * (r % 64) + 8192 * (r // 64) + (col % 4) + 512 * ((col % 64) // 4) + 256 * (col // 64)
    tiles = dq_accum.reshape(b, h, s // tile, tile * d)
    vals = tiles.index_select(3, off.reshape(-1)).reshape(b, h, s // tile, tile, d)
    dq = vals.reshape(b, h, s, d).permute(0, 2, 1, 3)
    return (dq * scale).to(torch.bfloat16)
