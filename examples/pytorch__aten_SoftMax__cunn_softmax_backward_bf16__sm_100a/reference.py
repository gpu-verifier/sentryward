# Source: https://github.com/pytorch/pytorch/blob/43c65fea9019d7722a5cbb4ef70313279bba9af2/aten/src/ATen/native/cuda/SoftMax.cu
import torch


def reference(output, grad_times_output):
    # SoftMaxBackwardEpilogue (SoftMax.cu L80-L91) in cunn_SoftMaxBackward: the kernel's gradOutput is tmp = grad * output
    # (softmax_backward_cuda_out L1484); grad_input = tmp - output * sum_row(tmp), float accumulation, stored bf16.
    y = output.float()
    t = grad_times_output.float()
    return (t - y * t.sum(dim=-1, keepdim=True)).to(output.dtype)
