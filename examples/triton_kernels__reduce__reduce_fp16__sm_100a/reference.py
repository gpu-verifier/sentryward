# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/triton_kernels/triton_kernels/reduce.py
"""triton_kernels reduce over dim 0 without mask, scale or postprocess: Y = X.sum(dim=0) (f32), as upstream reduce_torch."""


def reference(X):
    return X.sum(dim=0)
