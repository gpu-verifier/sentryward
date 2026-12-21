# Source: https://github.com/tile-ai/tilelang/blob/439e5cec1a676adf8acbb2dfe91bd2d69a4119a7/examples/deepseek_mhc/example_mhc_bwd.py
# (sinkhorn_forward L21-L29: R = Sinkhorn(exp(M)); method A L202-L210: the reference gradient dL/dM by autograd;
#  sinkhorn_bwd_implicit_cg(out=R, dout=dR) L85-L181: the same gradient by implicit differentiation of the fixed point)
"""Implicit (fixed-point) gradient of the Sinkhorn normalization, from its output R and the upstream gradient dR.

At the Sinkhorn fixed point R = diag(u) exp(M) diag(v) with unit row and column sums, dL/dM = (dR - x1[i] - x2[j]) * R,
where (x1, x2) solves the 2n x 2n system  [[I, R], [R^T, I]] [x1; x2] = [rowsum(R*dR); colsum(R*dR)]  (the system the
kernel's matvec_A L50-L63 and right-hand side L114-L115 state). This is the limit of upstream's autograd reference
(gradient through the Sinkhorn iterations) at convergence.

The system is singular at a doubly stochastic R (null vector z = (1, -1)), and the right-hand side is orthogonal to z
(both halves sum to sum(R*dR)). The reference takes the minimum-norm solution, x = (A + z z^T / (2n))^-1 b, which is
the solution conjugate gradient started at x = 0 converges to; the gradient does not depend on which solution is taken.
The solve is exact Gaussian elimination (no pivoting: A + z z^T / (2n) is symmetric positive definite for a positive
doubly stochastic R), written with slices so it is independent of the kernel's CG iteration count and its EPS = 1e-10
safeguard (L18, L146-L173), which are not part of the mathematical operator.
"""
import torch


def reference(out, dout):
    R, dR = out, dout
    S, n, _ = R.shape
    N = 2 * n
    c = 1.0 / N
    i = torch.arange(n, device=R.device)
    eye = torch.where(i.view(n, 1) == i.view(1, n), 1.0, 0.0)
    zero = torch.zeros_like(R)
    top = torch.cat([zero + (eye + c), R - c], dim=2)                       # rows of x1: [I + J/2n, R - J/2n]
    bottom = torch.cat([R.transpose(1, 2) - c, zero + (eye + c)], dim=2)    # rows of x2: [R^T - J/2n, I + J/2n]
    RdR = R * dR
    b = torch.cat([RdR.sum(dim=2), RdR.sum(dim=1)], dim=1)                  # [S, 2n]
    aug = torch.cat([torch.cat([top, bottom], dim=1), b.unsqueeze(2)], dim=2)   # [S, 2n, 2n + 1]
    # Forward elimination. After step k, row i > k keeps only its columns k+1 .. 2n (rhs last).
    rows = [aug[:, r, :] for r in range(N)]
    pivots = []
    for k in range(N):
        p = rows[k]                      # columns k .. 2n
        pivots.append(p)
        for r in range(k + 1, N):
            rows[r] = rows[r][:, 1:] - (rows[r][:, 0:1] / p[:, 0:1]) * p[:, 1:]
    # Back substitution: pivots[k] holds U[k, k .. 2n-1] and the rhs at its last column.
    x = [None] * N
    for k in reversed(range(N)):
        p = pivots[k]
        acc = p[:, N - k:N - k + 1]
        for j in range(k + 1, N):
            acc = acc - p[:, j - k:j - k + 1] * x[j]
        x[k] = acc / p[:, 0:1]
    x = torch.cat(x, dim=1)                                                 # [S, 2n]
    x1, x2 = x[:, :n], x[:, n:]
    return (dR - x1.unsqueeze(2) - x2.unsqueeze(1)) * R
