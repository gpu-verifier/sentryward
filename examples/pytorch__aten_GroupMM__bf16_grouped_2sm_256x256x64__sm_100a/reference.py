"""Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/GroupMM.cu
torch._grouped_mm(A, B, offs) with A 2D row-major and B 3D row-major (K x N per group, N contiguous): for group g,
out[offs[g-1]:offs[g]] = A_g @ B[g] (ideal real, fp32 accumulation, bf16 result; CUTLASS LinearCombination with alpha 1 and
void C).
"""
import torch


def reference(A0, A1, A2, A3, B0, B1, B2, B3, alpha, table_problem_sizes, table_scheduler_problem_sizes, table_stride_output,
              table_stride_A, table_stride_B):
    # The shape-array tables are passed for the binding only (as in the corpus GroupMM reference).
    return tuple((alpha * (a.float() @ b.float())).to(torch.bfloat16) for a, b in ((A0, B0), (A1, B1), (A2, B2), (A3, B3)))
