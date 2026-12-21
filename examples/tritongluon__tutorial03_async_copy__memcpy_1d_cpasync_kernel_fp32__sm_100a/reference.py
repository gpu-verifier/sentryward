"""python/tutorials/gluon/03-async-copy.py memcpy_1d_cpasync_kernel: out = in (upstream test compares to the input)."""
def reference(X):
    return X.clone()
