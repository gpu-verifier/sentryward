# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/m3_router_gemv.py
# "Low-M fp32 router projection: logits[M, E] = float(x[M, K]) @ W[E, K]^T"
import torch


def reference(x, w):
    return x.float() @ w.t()
