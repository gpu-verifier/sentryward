# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/buildRelativeAttentionBiasKernel.cu
# (FasterTransformer bert_preprocess_kernels.cu; the HF T5Attention._relative_position_bucket formula)
"""TRT-LLM buildRelativeAttentionBias<bf16>: expand a [heads, num_buckets] T5 bias table to [heads, S, S].

rp = j - i; bidirectional: nb = num_buckets/2, bucket = nb if rp > 0 else 0, rp = |rp|;
max_exact = nb/2; bucket += rp if rp < max_exact else min(max_exact + int(log(rp/max_exact)/log(max_distance/max_exact)
* (nb - max_exact)), nb - 1), computed in fp32 as in the kernel. Bucket indices depend only on the shape, so they are
Python ints here; the result is the Toeplitz expansion out[h, i, j] = table[h, bucket(j - i)].
"""
import math
import struct
import torch


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def _bucket(rp, num_bucket, max_distance):
    nb = num_bucket // 2
    b = nb if rp > 0 else 0
    rp = abs(rp)
    max_exact = nb // 2
    if rp < max_exact:
        return b + rp
    v = f32(f32(f32(math.log(f32(rp / max_exact))) / f32(math.log(f32(max_distance / max_exact)))) * (nb - max_exact))
    return b + min(max_exact + int(v), nb - 1)


def reference(relative_attention_bias_table, seq_len, num_bucket, max_distance):
    S = seq_len
    # per relative position rp = -(S-1) .. S-1: V[:, rp + S - 1] = table[:, bucket(rp)]
    cols = [relative_attention_bias_table[:, b:b + 1] for b in
            (_bucket(rp, num_bucket, max_distance) for rp in range(-(S - 1), S))]
    V = torch.cat(cols, dim=1)
    rows = [V[:, S - 1 - i:2 * S - 1 - i].unsqueeze(1) for i in range(S)]
    return torch.cat(rows, dim=1)
