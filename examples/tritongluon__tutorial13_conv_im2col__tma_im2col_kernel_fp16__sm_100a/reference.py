# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/13-conv-im2col.py
# run_tma_im2col_simple: assert_close(out, inp.reshape(16, 32), atol=0, rtol=0).
def reference(inp):
    return inp.reshape(16, 32).clone()
