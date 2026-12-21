"""python/tutorials/gluon/01-intro.py memcpy_kernel: out[i] = in[i] for i < xnumel (test_memcpy asserts output == input)."""
def reference(X):
    return X.clone()
