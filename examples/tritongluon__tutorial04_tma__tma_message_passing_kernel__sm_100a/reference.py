"""python/tutorials/gluon/04-tma.py tma_message_passing_kernel: CTA 0 publishes arange(MESSAGE_SIZE) + 1000 through TMA, CTA 1
reads it back; test_tma_message_passing expects output == arange(16, int32) + 1000 (the message buffer holds the same)."""
import torch


def reference():
    m = torch.arange(16, dtype=torch.int32) + 1000
    return (m, m.clone())
