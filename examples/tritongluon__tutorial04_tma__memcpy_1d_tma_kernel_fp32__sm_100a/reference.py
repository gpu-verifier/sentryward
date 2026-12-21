"""python/tutorials/gluon/04-tma.py memcpy_1d_tma_kernel: out = in (upstream test compares to the input)."""
def reference(X):
    return X.clone()
