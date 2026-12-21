"""TensorRT-LLM MoE grouped GEMM (CUTLASS SM100 ptr-array TMA warp-specialized, bf16, PtrArrayNoSmem epilogue,
LinearCombination ScaleType::OnlyAlphaScaling), no swap_ab, fusion NONE.

Sources (pinned):
https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/moe/cutlass/launchers/moe_gemm_tma_ws_launcher.inl
https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/moe/cutlass/moe_kernels.cu
Expert e: D_e[m_e, N] = alpha * A_e[m_e, K] @ B_e[N, K]^T, bf16 output.
"""
import torch


def _expert(a, b, alpha):
    return (alpha * (a.float() @ b.float().T)).to(torch.bfloat16)


def reference(A0, A1, A2, A3, B0, B1, B2, B3, fixed_problem_shape_problem_shapes, fixed_scheduler_problem_shapes,
              fixed_mainloop_dA_array, fixed_mainloop_dB_array, fixed_epilogue_dD_array, alpha):
    # fixed_*: read-only shape/stride tables fixed by input.json; not used by the computation.
    return (_expert(A0, B0, alpha), _expert(A1, B1, alpha), _expert(A2, B2, alpha), _expert(A3, B3, alpha))
