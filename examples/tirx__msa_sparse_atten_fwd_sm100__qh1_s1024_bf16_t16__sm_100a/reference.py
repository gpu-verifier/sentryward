# Source: https://github.com/mlc-ai/TIRx-kernels/blob/16f05fc1dd50d4646b8790f3365f251216a1047a/tirx_kernels/ported/msa/
# Placeholder: the split-partial outputs follow the CSR schedule built by the MSA prepare launches; no reference is
# written because the run stops before equivalence.


def reference():
    raise NotImplementedError("reference deferred: run stops before equivalence")
