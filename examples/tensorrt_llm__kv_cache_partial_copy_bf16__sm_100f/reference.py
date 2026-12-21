# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/kvCachePartialCopy.cu
"""TRT-LLM kvCacheBlockPartialCopy: copy the first numTokensToCopy tokens of every (layer plane, head) of a KV block.

Block layout [numLayers * kvFactor, numHeads, tokensPerBlock, numHidden]; the result is the copied prefix.
"""
import torch


def reference(src, num_tokens):
    return src[:, :, :num_tokens, :].clone()
