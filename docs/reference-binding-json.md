# Reference binding (`reference_binding.json`)

The binding identifies corresponding symbolic inputs and outputs and supplies
metadata for capturing `reference(...)`. Its schema is
`spverify.equivalence-mapping.v1`. In the public pipeline, **left is the Python
reference and right is the PTX kernel**.

Pass the file with `--reference-binding` or `reference_binding=`. If omitted,
Sentryward looks beside the reference file, then in its parent directory.

## Mapping fields

| Field | Meaning |
| --- | --- |
| `schema` | `spverify.equivalence-mapping.v1` |
| `left_inputs`, `right_inputs` | Input identities and layouts for the two sides |
| `outputs` | Output correspondence to prove |
| `output_value_semantics` | `ideal_real` |
| `reference` | Capture argument and optional output metadata, described below |
| `provenance` | Optional source metadata and recorded fixed-input scope, described below |
| `checker_context` | Optional explicit premises for the equivalence engine; advanced checker input, not inferred from a kernel name or previous proof |

Each input side has `allocations`, mapping side-specific allocation IDs to shared
logical names; `parameters`, mapping symbolic parameter names; and `layouts`,
indexed by side-specific allocation ID. A layout gives `source_offset`,
`target_offset`, `element_bytes`, `shape`, `source_strides_bytes` and
`target_strides_bytes`, in bytes. The target is the common logical layout used
for comparison; both sides must agree on it. Source strides need not be dense:
sorted by size, each stride must be a positive multiple of `element_bytes` and at
least the byte extent of all smaller-stride axes, so that every byte offset
denotes at most one element (for example shape `[7, 4, 128]`, 2-byte elements,
strides `[1040, 256, 2]`). Other layouts are refused. Allocation IDs identify the
expression producer's storage; they are not CUDA pointer values and should not be
invented independently of that producer.

A single dense output uses `outputs.kind: "dense_tensor"`, with
`left_allocation`, `right_allocation`, `left_offset`, `right_offset`,
`element_bytes`, `shape`, `left_strides_bytes` and `right_strides_bytes`.
Multiple outputs use `kind: "dense_tensors"` and a `tensors` array of these
records. Output coverage must be complete for an overall `verified` result.
Only the bytes a record compares matter: padding, other fields and bytes outside
the tensor may hold any value, including a never-written one. Each compared byte
must be written by the kernel.

An output record may leave part of its tensor uncompared with `uncompared`, a
nonempty list of boxes in the tensor's own coordinates: one `start` and `stop`
entry per axis, `start < stop <= shape`. Elements inside a box are not compared
on either side, and the kernel's stores to them are not analysed as outputs.
Every other element is compared, and an uninitialized value that reaches a
compared element still blocks. A malformed box, or boxes that cover every element
of the tensor, is invalid input (`invalid_uncompared_region`). This differs from
`"compare": false` in input.json, which leaves a whole kernel object that the
binding does not map out of the comparison
([uncompared outputs](input-json.md#uncompared-outputs)).

```json
{
  "kind": "dense_tensor",
  "left_allocation": "out",
  "right_allocation": "out",
  "left_offset": 0,
  "right_offset": 0,
  "element_bytes": 4,
  "shape": [4, 128],
  "left_strides_bytes": [512, 4],
  "right_strides_bytes": [512, 4],
  "uncompared": [{"start": [0, 100], "stop": [4, 128]}]
}
```

See the complete [WeightNorm binding](../examples/pytorch__aten_WeightNorm__sm_100a/reference_binding.json)
for two tensor inputs and two outputs. It pairs with this [kernel input](../examples/pytorch__aten_WeightNorm__sm_100a/input.json)
and [reference function](../examples/pytorch__aten_WeightNorm__sm_100a/reference.py).

## Reference arguments

`reference.arguments` is a required array in Python function parameter order.
Each entry has a unique nonempty `name` and one of these forms:

| Form | Fields and derivation |
| --- | --- |
| Tensor | `name`, `allocation`, `dtype`; optional `shape` and byte `offset`. Shape defaults to the matching `left_inputs.layouts` shape; offset defaults to its `source_offset` or 0. Supply metadata that cannot be derived explicitly. Dtype is never guessed from byte width. |
| Kernel scalar | `name`, `parameter`, optional `parameter_offset` (0). Resolves exactly one concrete kernel `arguments` record at that parameter and byte offset. |
| Constant scalar | `name`, `value`. The value is passed to the reference. |

This fragment illustrates all three forms; the surrounding mapping must describe
its allocations and outputs:

```json
{
  "reference": {
    "arguments": [
      {"name": "x", "allocation": "6:global1:x", "dtype": "float32"},
      {"name": "n", "parameter": 1},
      {"name": "epsilon", "value": 0.00001}
    ]
  }
}
```

A kernel scalar is read from a direct `arguments` record with the same selector;
an integer selector is not matched to a differently spelled PTX parameter name,
and `field` aliases are not expanded. Missing or ambiguous values are errors.

Within reference argument and output metadata, an object with exactly one `input`
key is a JSON pointer into the kernel input, resolved recursively:

```json
{"name": "grid_x", "value": {"input": "/launch/grid_dim/0"}}
```

Array indices are zero-based; pointer tokens escape `~` as `~0` and `/` as `~1`.
A missing path is an error. Pointers are not available elsewhere in the mapping:
use concrete layout and output-mapping values.

## Reference outputs and guarantees

Capture output metadata normally derives from the dense output mapping's
`left_allocation`, `shape` and `left_offset`. If it cannot be derived, provide
`reference.outputs`, an array of `allocation`, `shape` and optional byte `offset`
records in reference return order.

Layouts describe correspondence; they do not assert that tensor elements are
nonzero, finite, positive or in a particular range. Explicit checker premises
must come from a justified input contract. See the
[equivalence contract](#equivalence-contract).

## Equivalence contract

With a Python reference, Sentryward runs the synchronization check, including
race freedom, before establishing numerical equivalence. The reference defines a
partial function: a proof requires the PTX and reference to have the same domain
and equal outputs on that domain, so matching undefined cases do not by
themselves invalidate a proof. Total definedness on every possible tensor input
is a separate property; an informational `total_definedness_not_proven`
diagnostic can coexist with `verified`.

The numerical model uses ideal real arithmetic with storage and index
interpretation. It does not prove bit-for-bit floating-point equality. A failed
proof is `equivalence_not_proven`, not a counterexample. Reference `f32` and
`f64` literals denote their nearest binary32/binary64 value. The model uses one
range premise, the assumption `floating_values_in_range` (enabled by default;
[assumptions](assumptions.md#floating-values-stay-in-range)).

**PTX values: constant propagation in the instruction's own type.** Where PTX
semantics fix a floating value, the comparison uses that value, computed as the
instruction computes it in its own type; every other floating value is an ideal
real.

- **Exact constants.** An operation whose operands are all exact constants
  (literals, fixed launch parameters and values computed only from them) has its
  rounded result: binary32/binary64 `add`, `sub` and `mul` rounding to nearest
  even, `div` and `fma` with explicit `.rn`, and `cvt` to `f16`, `bf16`, `f32` or
  `f64` with `.rn`, `.rz`, `.rm` or `.rp`. An `add` or `sub` that reads a
  default-rounding `mul` is not folded, since PTX may contract the pair into an
  `fma` (PTX ISA, `mul`). Saturating, flushing or other conversions and
  approximate instructions stay ideal.
- **Hardware infinities.** When every value the hardware may produce for an
  instruction under the evaluations PTX permits (rounding modes, `.ftz`,
  contraction) is one infinity, that value is the infinity; for example
  `-FLT_MAX * log2(e)` rounds to -inf, where the ideal value is about -4.9e38.
  Such an infinity is tracked through its uses; one that reaches an operation
  whose hardware value it does not determine (for example a reassociated sum)
  stops the output family (`hardware_value_not_determined`). A `cvt.sat` of +inf
  is not handled
  (`saturation_input_finiteness_not_proven`). An infinity written as a PTX
  literal keeps the model's extended-real arithmetic.

The value sets follow PTX semantics, each cited from the PTX ISA:

- Instructions with rounding modifiers are IEEE-754 compliant (floating-point
  instructions); `mul`, `add` and `sub` without a modifier round to nearest even.
- Default-rounding mul/add and mul/sub sequences may be contracted into `fma`
  (`mul`).
- `.ftz` flushes subnormal operands and results to a zero of their sign.
- `.sat` limits a conversion to [0.0, 1.0], so `cvt.sat` of -inf is +0.0 (`cvt`).
- `ex2.approx.f32` of a finite argument is within 2 ulp of the correctly rounded
  result, so it is never taken to be 0; `ex2.approx` of -inf is +0.0 (`ex2`).
- `max` of +inf and `min` of -inf without `.NaN` are that infinity, also for a
  NaN operand; `max.NaN` and `min.NaN` return NaN for one.

A -MAX_T operand of a `max` (+MAX_T of a `min`) that cannot decide it is dropped,
with or without the range premise, as described under
[floating values stay in range](assumptions.md#floating-values-stay-in-range).

Reduction stores (`cp.reduce.async.bulk`) combine each element of the
shared-memory payload into the global element at the same offset. The compared
value of such an element is its prior contents (the last plain store, or else the
initial input value) combined with every contribution. A floating-point `add` is
an ideal real sum, so arrival order does not matter; an integer `add` is modulo
2^w; integer `min` and `max` are exact. Supported are `add` on `f32`, `u32`,
`s32` and `u64`, and `min` and `max` on `u32`, `s32`, `u64` and `s64`; other
operators or types are refused (`reduction_operation_unsupported`,
`scalar_fold_operation_unsupported`). Also refused: reading a reduced element
(`reduced_read_unsupported`), different operators on one element
(`mixed_reduction_operations`), a reduction or store that overlaps a reduced
element only in part (`reduction_partial_overlap_unsupported`), a reduction at a
symbolic position (`symbolic_reduction_unsupported`), and a reduction into an
allocation without initial contents before any store covers the element
(`uninitialized_memory_read`).

See [output.json](output-json.md) for check statuses and diagnostics.

## Reference provenance

The optional `provenance` object supplies source and fixed-input metadata; there
is no separate provenance file or CLI argument. Ordinary reference tensors and
scalar arguments belong in `reference`, not here. Example bindings use these
fields:

| Field | Meaning |
| --- | --- |
| `source`, `upstream` | Source description and upstream source URLs |
| `sha256`, `optimized_input_sha256` | Recorded input digest (corpus files use both names) |
| `ptx_sha256` | Recorded PTX file digest |
| `scope` | Human-readable description of the recorded specialization |
| `scope_branch_choices` | Recorded branch choices |
| `scope_shape_arrays` | Recorded shape arrays |

See a [complete binding example](../examples/pytorch__aten_WeightNorm__sm_100a/reference_binding.json#provenance).
These records do not authorize assuming arbitrary tensor values. The optional
fixed-input context adapter checks source hashes and scope before using its
supported concrete input facts, and its context receipt records the actual source
identities. Kernel reads of a verified `shape_arrays` table are replaced by the
declared values as well as reference reads, because the race-free,
memory-complete run of the same input proved that the kernel never writes the
table. A source URL or prose `scope` alone is not a checked numerical premise.
Changing an input requires reviewing its provenance rather than copying a
successful earlier receipt.

## Reference function requirements

Reference capture needs the optional PyTorch dependency, but no GPU or concrete
tensor contents. Pass parameters and buffers explicitly as function arguments.
Input mutation, implicit module state, data-dependent control and unsupported
PyTorch operations can prevent capture. Outputs must be tensors with at least
one dimension. The reference function executes as Python code during capture.
