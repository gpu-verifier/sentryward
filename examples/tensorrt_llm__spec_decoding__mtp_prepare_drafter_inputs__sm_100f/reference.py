# Source: https://github.com/NVIDIA/TensorRT-LLM/blob/bfc62e8e33436c4846ce0787d63aef964ad322d5/cpp/tensorrt_llm/kernels/speculativeDecoding/mtpKernels.cu#L66-L175
"""MTP prepare drafter inputs, generation requests only: shift the past draft tokens by one and append the last
accepted token; copy each request's past hidden states [numMTPModules, hidden]."""
import torch


def reference(past_hidden_0, past_hidden_1, past_hidden_2, past_hidden_3,
              past_tokens_0, past_tokens_1, past_tokens_2, past_tokens_3, accepted_tokens, num_accepted_tokens):
    toks = [past_tokens_0, past_tokens_1, past_tokens_2, past_tokens_3]
    last = accepted_tokens.gather(1, (num_accepted_tokens.long() - 1).unsqueeze(1))   # [B, 1]
    ids = torch.cat([torch.cat([t[1:], last[b]]) for b, t in enumerate(toks)])
    hid = torch.cat([past_hidden_0, past_hidden_1, past_hidden_2, past_hidden_3], 0)
    return ids, hid
