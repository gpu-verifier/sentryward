"""python/tutorials/gluon/02-layouts.py memcpy_2d_kernel: out[x, y] = in[x, y] (test compares output to input)."""
def reference(X):
    return X.clone()
