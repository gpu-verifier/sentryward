# Source (upstream test reference): https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/tests/test_mega_mhc.py
#   mhc_reference L123-L210 (normal mode: shifted_prev_mix None, sf_layout 'bf16'), _sinkhorn_reference L114-L120;
#   make_inputs L22-L56 (hc_mult 4, 24 hc outputs, hc_norm_eps 2e-5, hc_pre_eps 3e-4, hc_post_scale 1.25,
#   sinkhorn_eps 2e-6, 10 Sinkhorn iterations, rmsnorm eps 7e-6, scale 1.25); logical_outputs L213-L222 (compared outputs
#   new_residual, new_post_mix, new_comb_res_mix, y_bf16; new_prev_mix only when shifted).
# API: csrc/apis/mega_mhc.hpp L41-L80 (shapes/dtypes); layout/mega_mhc.cuh MixArgs L51-L62, NormArgs L64-L77.
"""DeepGEMM mega mHC, normal mode, bf16 output (T 64, hidden 4096, hc_mult 4).

new_residual = bf16(x * post_mix + comb_res_mix^T residual)                          (L145-L148)
mixes = (new_residual.flatten @ fn^T) * rsqrt(mean(new_residual^2) + hc_norm_eps) * scales + bases   (L152-L166)
pre = sigmoid(mixes[:, :4]) + hc_pre_eps; new_post_mix = sigmoid(mixes[:, 4:8]) * hc_post_scale    (L167-L170)
new_comb_res_mix = Sinkhorn(mixes[:, 8:].view(4, 4)): softmax(-1) + eps, col-normalize, then 9 x (row, col)   (L114-L120)
y_bf16 = bf16(n * rsqrt(mean(n^2) + rmsnorm_eps) * weight * rmsnorm_scale), n = bf16(sum_i new_residual[i] * pre[i])  (L176-L184)
softmax / sigmoid are written with exp; in-place ops rewritten.
fn is float32 (the kernel reads it as tf32; tf32 operands are treated as reals; the test disables tf32 for its matmul).
"""
import torch

HC = 4
ITERS = 10                       # num_sinkhorn_iters (MixArgs offset 56 = 10, test L45): static loop bound


def _sig(v):
    return 1.0 / (1.0 + torch.exp(-v))


def reference(x, residual, post_mix, comb_res_mix, fn, mix_scales, mix_bases, rmsnorm_weight,
              hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, rmsnorm_eps, rmsnorm_scale):
    t, h = x.shape
    nr = x.float().unsqueeze(1) * post_mix + torch.einsum("tij,tih->tjh", comb_res_mix, residual.float())
    new_residual = nr.to(torch.bfloat16)
    rf = new_residual.float()
    mixes = rf.reshape(t, HC * h) @ fn.t()                                        # [T, 24]
    sqr = (rf * rf).sum(dim=(1, 2))
    mixes = mixes * torch.rsqrt(sqr / (HC * h) + hc_norm_eps).unsqueeze(1)
    scales = torch.cat((mix_scales[0:1].expand(HC), mix_scales[1:2].expand(HC), mix_scales[2:3].expand(HC * HC)))
    mixes = mixes * scales + mix_bases
    pre = _sig(mixes[:, :HC]).unsqueeze(2) + hc_pre_eps                         # [T, 4, 1]
    new_post_mix = (_sig(mixes[:, HC:2 * HC]) * hc_post_scale).unsqueeze(2)     # [T, 4, 1]
    v = mixes[:, 2 * HC:].reshape(t, HC, HC)
    e = torch.exp(v - v.amax(dim=-1, keepdim=True))
    v = e / e.sum(dim=-1, keepdim=True) + sinkhorn_eps
    v = v / (v.sum(dim=-2, keepdim=True) + sinkhorn_eps)
    for _ in range(ITERS - 1):
        v = v / (v.sum(dim=-1, keepdim=True) + sinkhorn_eps)
        v = v / (v.sum(dim=-2, keepdim=True) + sinkhorn_eps)
    n = (rf * pre).sum(dim=1).to(torch.bfloat16).float()                         # [T, H]
    y = n * torch.rsqrt((n * n).mean(dim=1) + rmsnorm_eps).unsqueeze(1) * (rmsnorm_weight.float() * rmsnorm_scale)
    return new_residual, new_post_mix, v, y.to(torch.bfloat16)
