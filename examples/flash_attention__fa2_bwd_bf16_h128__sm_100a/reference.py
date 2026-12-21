# Source: https://github.com/Dao-AILab/flash-attention/blob/cc7b69d4b67145f3822bd75344e3877eccd3c34e/csrc/flash_attn/src/flash_bwd_kernel.h
# Experiment override (fixes/warpmma-sibling-20261206/dqaccum/override-perm), not part of the benchmark package.
# dQaccum is returned in the order FA2 stores it, derived from the source at cc7b69d4:
#  - flash_bwd_kernel.h, compute_dq_dk_dv_1colblock (Seq_parallel=true, Is_last=false from
#    compute_dq_dk_dv_seqk_parallel): gdQaccum = make_tensor(dq_accum_ptr + row_offset_dq_accum,
#    Shape<kBlockM, kHeadDim>, make_stride(h * d_rounded, _1)); GmemLayoutAtomdQaccum = GmemTiledCopydQaccumAtomicAdd
#    (Seq_parallel); tdQgdQaccum = gmem_thr_copy_dQaccum.partition_D(gdQaccum); acc_dq = partition_fragment_C(
#    tiled_mma_dq, Shape<kBlockM, kHeadDim>); "for (int i = 0; i < size(acc_dq); ++i) { atomicAdd(&tdQgdQaccum(i), acc_dq(i)); }"
#  - kernel_traits.h, Flash_bwd_kernel_traits: GmemTiledCopydQaccumAtomicAdd = make_tiled_copy(..., Layout<Shape<_8,_32>,
#    Stride<_32,_1>> (threads), Layout<Shape<_1,_1>> (values)); TiledMmadQ = TiledMMA<MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>,
#    Layout<Shape<AtomLayoutMdQ, kNWarps / AtomLayoutMdQ, _1>>, Tile<16 * AtomLayoutMdQ, 16 * kNWarps / AtomLayoutMdQ, _16>>.
#  - This launch (PTX entry name): Flash_bwd_kernel_traits<128, 64, 128, 8, 2, 4, 2, false, false, bf16>, i.e.
#    kHeadDim 128, kBlockM 64, kNWarps 8, AtomLayoutMdQ 2: dQ TiledMMA 2 x 4 warps, tile 32 x 64.
# Per m-block tile (64 rows x 128 columns of one (b, h)), thread tid = 32 w + lane, w = wm + 2 wn, lane = 4 g + t,
# fragment index i = v0 + 2 v1 + 4 fm + 8 fn1 + 16 fn2 (CuTe column-major over ((2,2), MMA_M 2, MMA_N (2,2))):
#   acc_dq(i) is dQ[16 wm + 32 fm + g + 8 v1][8 wn + 32 fn1 + 64 fn2 + 2 t + v0]   (SM80 16x8 C fragment, TiledMmadQ)
#   tdQgdQaccum(i) is stored [w + 8 (i % 8)][lane + 32 (i // 8)]                     (8 x 32 thread copy, 8 x 4 values)
# so stored[wm + 2 wn + 8 v0 + 16 v1 + 32 fm][t + 4 g + 32 fn1 + 64 fn2] = dQ[g + 8 v1 + 16 wm + 32 fm][v0 + 2 t + 8 wn + 32 fn1 + 64 fn2].
# PTX check (corpus flash_attention__fa2_bwd_bf16_h128__sm_100a.ptx): atom address (tid >> 5) * row_stride + (tid & 31)
# (line 1015), 8 row steps of 8 rows (%rd175) and 4 column steps of 128 bytes (lines 3655-3694); payloads c0..c3 of
# the dQ mma.sync in order (%r11, %r10, %r9, %r8 to rows +0, +8, +16, +24); the MMAs sharing A (dS rows) differ by fn and
# those sharing B (K columns) by fm (lines 3530-3542, 3590ff); A row step 16 wm = bit 5 of tid x 1024 elements and
# 32 fm = 4096 bytes; B column step 8 wn = (tid >> 3) & 24, 32 fn1 = ldmatrix matrices 2, 3 (tid & 16), 64 fn2 = +16384
# bytes (lines 3152-3194). Stored row 0, column 31 holds lane 31's fragment element 0: dQ row 7, column 6.
"""FA2 backward main kernel (seqk-parallel, non-causal, no dropout), per (b, h):
P = exp2(scale_log2 * QK^T - log2(e) * LSE) (= exp(scale QK^T - LSE)); dS = P * (dO V^T - dPsum);
dV = bf16(P)^T dO; dK = bf16(scale * bf16(dS)^T Q); dQaccum_out = dQaccum_in + Perm(bf16(dS) K) (unscaled, fp32),
Perm the per-64-row-tile element order in which FA2 stores dQaccum (above). dK and dV as in the benchmark reference.
Tensors as (b, h, s, d); LSE / dPsum (b, h, s).
"""
import math
import torch

LOG2_E = math.log2(math.e)


def stored_order(dq):
    """dQ (b, h, s, 128) -> FA2's stored dQaccum order: per 64-row tile, source dims (fm, wm, v1, g | fn2, fn1, wn, t, v0)
    become destination dims (fm, v1, v0, wn, wm | fn2, fn1, g, t)."""
    batch, heads, rows, dim = dq.shape
    tiles = dq.reshape(batch, heads, rows // 64, 2, 2, 2, 8, 2, 2, 4, 4, 2)
    #         dims:      0      1      2         3fm 4wm 5v1 6g 7fn2 8fn1 9wn 10t 11v0
    return tiles.permute(0, 1, 2, 3, 5, 11, 9, 4, 7, 8, 6, 10).reshape(batch, heads, rows, dim)


def reference(Q, K, V, dO, LSE, dPsum, dQaccum, scale, scale_log2):
    p = torch.exp2((Q.float() @ K.float().transpose(-1, -2)) * scale_log2 - (LSE * LOG2_E).unsqueeze(-1))
    ds = p * ((dO.float() @ V.float().transpose(-1, -2)) - dPsum.unsqueeze(-1))
    pb = p.to(Q.dtype).float()
    dsb = ds.to(Q.dtype).float()
    dq = dQaccum + stored_order(dsb @ K.float())
    dk = ((dsb.transpose(-1, -2) @ Q.float()) * scale).to(Q.dtype)
    dv = (pb.transpose(-1, -2) @ dO.float()).to(Q.dtype)
    return dq, dk, dv
