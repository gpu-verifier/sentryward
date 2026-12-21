# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/blockCausalLayout.cu
# (host model of the same arithmetic: tensorrt_llm/_torch/visual_gen/cache/block_causal_kv_cache.py _host_causal_block)
"""TRT-LLM blockCausalLayout: per causal block, the KV page list, its TRTLLM offset encoding, the key length, the
own-token slots and the private-page copy lists.

The plan (visible ranges, full pages, partial-page segments and their private slots) depends only on the scalars and
is replayed here in Python exactly as planCausalBlock computes it; the outputs gather table / private_pages entries.
"""
import torch

NCB, CBS, TPP, SHIFT = 4, 32, 32, 5
POOL, NPAGES, NPRIV = 32, 16, 4
PAST, FIXED, WINDOW = 200, 40, 100
KVF, KVOFF, RPP = 2, 1, 512


def _plan(i):
    cbb = PAST + i * CBS
    wb = max(FIXED, cbb - WINDOW)
    rb, re = [], []
    def add(b, e):
        if e > b:
            rb.append(b); re.append(e)
    if wb <= FIXED:
        add(0, cbb)
    else:
        add(0, FIXED); add(wb, cbb)
    nr = len(rb)
    fpb = [(rb[r] + TPP - 1) >> SHIFT for r in range(nr)]
    fpe = [max(fpb[r], re[r] >> SHIFT) for r in range(nr)]
    def bpage(b):
        return rb[b // 2] >> SHIFT if b % 2 == 0 else (re[b // 2] - 1) >> SHIFT
    segs, committed, slot = [], 0, 0
    for lane in range(32):
        bnd, rng = lane // 2, lane % 2
        length = 0
        if bnd < 2 * nr and rng < nr:
            page = bpage(bnd)
            same = bnd > 0 and bpage(bnd - 1) == page
            full = any(fpb[r] <= page < fpe[r] for r in range(nr))
            if not same and not full:
                sb = max(rb[rng], page * TPP)
                se = min(re[rng], (page + 1) * TPP)
                length = max(0, se - sb)
                committed += max(0, min(se, PAST) - sb)
                if length > 0:
                    segs.append((sb, slot))
        slot += length
    nfp = sum(fpe[r] - fpb[r] for r in range(nr))
    return dict(nr=nr, fpb=fpb, fpe=fpe, segs=segs, nfp=nfp, nps=slot, ncp=committed)


def _pos_at(plan, k):
    segs = plan["segs"]
    s = 0
    while s + 1 < len(segs) and k >= segs[s + 1][1]:
        s += 1
    return segs[s][0] + (k - segs[s][1])


def reference(table, private_pages):
    t64 = table.long()
    p64 = private_pages.long().reshape(-1)
    const = lambda v: t64.new_zeros(1) + v
    tab = lambda j: t64[j:j + 1]
    prv = lambda i, j: p64[i * NPRIV + j:i * NPRIV + j + 1]
    pages, offs, seqkv, own, cps, cpd, kps, kpd = [], [], [], [], [], [], [], []
    for i in range(NCB):
        pl = _plan(i)
        fr0 = pl["fpe"][0] - pl["fpb"][0] if pl["nr"] > 0 else 0
        row = []
        for j in range(POOL):
            if j < pl["nfp"]:
                row.append(tab(pl["fpb"][0] + j if j < fr0 else pl["fpb"][1] + (j - fr0)))
            elif j < pl["nfp"] + NPRIV:
                row.append(prv(i, j - pl["nfp"]))
            else:
                row.append(const(0))
        view = torch.cat(row)
        pages.append(view)
        offs.append(torch.cat([view * KVF, view * KVF + KVOFF]))
        seqkv.append(const(pl["nfp"] * TPP + pl["nps"] + CBS))
        for t in range(CBS):
            k = pl["nps"] + t
            own.append(prv(i, k >> SHIFT) * TPP + (k & (TPP - 1)))
        for k in range(3 * (TPP - 1)):
            if k < pl["ncp"]:
                pos = _pos_at(pl, k)
                kps.append(tab(pos >> SHIFT) * RPP + (pos & (TPP - 1)))
                kpd.append(prv(i, k >> SHIFT) * RPP + (k & (TPP - 1)))
            else:
                kps.append(const(-1)); kpd.append(const(-1))
        nps = pl["nps"]
        own_first = prv(i, nps >> SHIFT) * TPP + (nps & (TPP - 1))
        for t in range(2 * (TPP - 1)):
            k = pl["ncp"] + t
            if k < nps:
                pos = _pos_at(pl, k)
                cps.append(const(pos - PAST))
                cpd.append(prv(i, k >> SHIFT) * TPP + (k & (TPP - 1)))
            else:
                cps.append(const(i * CBS)); cpd.append(own_first)
    i32 = torch.int32
    return (torch.cat(pages).reshape(NCB, POOL).to(i32), torch.cat(offs).reshape(NCB, 2, POOL).to(i32),
            torch.cat(seqkv).to(i32), torch.cat(own), torch.cat(cps), torch.cat(cpd), torch.cat(kps), torch.cat(kpd))
