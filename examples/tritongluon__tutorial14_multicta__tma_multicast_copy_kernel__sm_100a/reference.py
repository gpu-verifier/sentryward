# Source: https://github.com/triton-lang/triton/blob/59231e1093a6a66fed065821231d488cc881b123/python/tutorials/gluon/14-multicta.py
# test_tma_multicast_copy: assert_close(out, inp, atol=0, rtol=0).
def reference(inp):
    return inp.clone()
