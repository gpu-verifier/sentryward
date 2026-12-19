# Kernel input (`input.json`)

The kernel input specializes one PTX entry at a launch configuration. It supplies
concrete control values and memory identities, not a tensor-data test vector.
The required schema is exactly `spverify.kernel-input/v1`. Unknown top-level fields are rejected.

## Minimal example

A kernel with a pointer at parameter 0 and a 32-bit size at parameter 1:

```json
{
  "schema": "spverify.kernel-input/v1",
  "launch": {"grid_dim": [1, 1, 1], "block_dim": [128, 1, 1]},
  "declarations": [
    {"parameter": 0, "type": "pointer", "space": "global", "object": "x"}
  ],
  "arguments": [
    {"parameter": 1, "type": "u32", "value": 128}
  ]
}
```

For complete real inputs, see [the kernel examples](../examples/results.md).

## Top-level fields

| Field | Format and meaning |
| --- | --- |
| `schema` | Required format identifier above |
| `entry` | Optional PTX entry name; specify it when selection would be ambiguous |
| `launch` | Required object: `grid_dim` and `block_dim` are three positive integers; optional `cluster_dim` has the same form; optional `dynamic_shared_bytes` is a nonnegative byte count |
| `declarations` | Optional array describing ABI fields, pointer identities and tensor-map identities |
| `arguments` | Optional array assigning concrete scalar values to ABI fields |
| `shape_arrays` | Optional array of concrete, read-only shape tables |
| `pointer_arrays` | Optional array of read-only pointer tables whose entries name input objects |
| `tma_descriptors` | Optional array describing tensor-map metadata |
| `branch_decisions` | Optional explicit branch choices; conclusions are conditional on them |
| `assumptions` | Optional Boolean overrides of the [named analysis assumptions](#assumptions) |
| `address_invariants` | Optional trusted address constraints; see [forms and semantics](assumptions.md#address-invariants) |
| `tensor_properties` | Optional trusted element properties of input objects; see [Tensor properties](#tensor-properties) |
| `allocation_alignments` | Optional trusted base alignments of input objects; see [Allocation alignments](#allocation-alignments) |
| `data_branch_loop_iterations` | Optional positive iteration bound for loops under `bounded_computation_loops`; default 4; does not itself enable that assumption |

Omitted arrays are empty. A value the analysis needs but the input omits produces a
diagnostic; it is never given an arbitrary concrete value.

Time and memory budgets are invocation options, not input fields; see the
[CLI and Python API](../README.md#verify-a-kernel). Reference arguments derive from this
file and [reference_binding.json](reference-binding-json.md); verification writes
[output.json](output-json.md).

## ABI fields and scalar values

A `parameter` selector is a zero-based PTX parameter index or its nonempty name.
`offset` is a byte offset inside that parameter, default 0, for packed structures.

| Declaration field | Format and meaning |
| --- | --- |
| `parameter`, `offset` | ABI location, as above |
| `type` | Required: a scalar type, `pointer` or `tensor_map` |
| `space` | Pointers only; must be `global` |
| `object` | Storage identity of a pointer or tensor map (not allowed on scalars). A pointer without one is named `input.arg<index>.<offset>` |
| `name` | Optional alias that named arguments refer to |
| `extent_bytes` | Pointers only: positive allocation size in bytes; see [Pointer extents](#pointer-extents) |
| `compare` | Only `false`, on a pointer declaration that names an `object`; see [Uncompared outputs](#uncompared-outputs) |

### Pointer extents

With `extent_bytes`, every load and store through the pointer, in every thread of the
launch, is checked against `[0, extent_bytes)`; an access whose exact address falls
outside is `undefined_behavior` with code `pointer_out_of_bounds`
([output-json.md](output-json.md#undefined-behavior)). Without it the pointer is
unbounded and its accesses are not size-checked. Declarations that name one `object`
share the smallest extent among them. A [pointer-table entry](#pointer-arrays) bounds
the pointers loaded from it with its own `extent_bytes` the same way.

```json
{
  "declarations": [
    {"parameter": 0, "type": "pointer", "space": "global", "object": "a", "extent_bytes": 400},
    {"parameter": 1, "type": "u32", "name": "n"}
  ],
  "arguments": [{"field": "n", "value": 100}]
}
```

Extents are trusted: the verifier does not see the allocation. Results record them
under `frontend_assumptions.pointer_contract`.

### Uncompared outputs

`"compare": false` marks an output that the equivalence check does not compare: a
workspace or cache that the kernel writes but the reference does not return. Outputs are
compared by default, so `true` is rejected.

- Every pointer declaration of the object must carry `"compare": false`
  (`inconsistent_pointer_declaration` otherwise).
- When a reference is given, the [reference binding](reference-binding-json.md) must not
  map the object as an output (`uncompared_output_is_mapped`), and the kernel must write
  it (`uncompared_output_not_written`); both are `invalid_input`.

The object's final contents are left out of the comparison, so a `verified` result does
not cover them; results list such objects under `internal.equivalence.uncompared_outputs`
([output-json.md](output-json.md#equivalence-receipts)). Accesses to the object are still
checked for races. A kernel output that is neither mapped nor declared uncompared still
stops the equivalence check (`unsupported`).

```json
{
  "declarations": [
    {"parameter": 0, "type": "pointer", "space": "global", "object": "out"},
    {"parameter": 1, "type": "pointer", "space": "global", "object": "workspace", "compare": false}
  ]
}
```

### Scalar arguments

A direct argument has `parameter`, optional `offset`, `type` and required `value`.
Scalar types are `u8/u16/u32/u64`, `s8/s16/s32/s64`, `b8/b16/b32/b64`, `f16/f32/f64`
and `bool`. Integers must fit their width, floating values must be finite, and Boolean
values must be JSON booleans. A pointer argument accepts only `null`.

A named argument has exactly `field` and `value` and binds every declaration with that
`name`:

```json
{
  "declarations": [{"parameter": 1, "offset": 8, "type": "u32", "name": "n"}],
  "arguments": [{"field": "n", "value": 128}]
}
```

The reference resolver does not expand named aliases: for a reference scalar selected by
`parameter`, use a direct argument record or an explicit JSON pointer in the
[binding](reference-binding-json.md).

## Shape arrays

Each record has `parameter`, optional `offset` (0), optional `element_type` (`s32`
default; also `u32`, `s64`, `u64`) and `shapes`: a nonempty rectangular array of
nonnegative dimensions that fit the element type. The table is a read-only input
contract, not just a hint for the reference.

```json
{
  "shape_arrays": [
    {"parameter": 2, "element_type": "s32", "shapes": [[16, 32], [16, 32]]}
  ]
}
```

## Pointer arrays

Each record has `parameter`, optional `offset` (0) and `entries`: a nonempty array
describing the global table that the 8-byte pointer field at that location points to.
Entry k is the pointer at table byte 8k. An entry is `null` or has `object` (the named
global storage), optional `byte_offset` (0) and optional `extent_bytes` (see
[pointer extents](#pointer-extents)).

```json
{
  "pointer_arrays": [
    {"parameter": 0, "offset": 1192,
     "entries": [{"object": "A.group0"}, {"object": "A.group1"}]}
  ]
}
```

The table is read-only input: the kernel must not write it. Loading a whole entry
yields a pointer to the named object; other loads from the table are unknown.
Distinct objects are distinct allocations; an entry naming an object declared elsewhere
in the input aliases it. Entries that share one buffer use one object with different
`byte_offset` values. The entries are trusted, not checked, and describe one launch;
results record them under `frontend_assumptions.pointer_array_contract`.

## Tensor properties

Each record states one property of the elements of an input object (a declared pointer
object, a `tma_descriptors` object or a pointer-array entry object), read as
`element_type` (`s16`, `u16`, `s32`, `u32`, `s64` or `u64`; one type per object).

| `property` | Extra fields | Meaning |
| --- | --- | --- |
| `injective` | none | The elements are pairwise distinct. |
| `injective_within_rows` | `row_elements` (positive); optional `distinct_elements` (positive, at most `row_elements`, default `row_elements`) | Row `r` holds elements `r*row_elements` to `r*row_elements + row_elements - 1`; within each row the first `distinct_elements` elements are pairwise distinct. Other elements are unconstrained. Example: top-k indices. |
| `lower_bound`, `upper_bound` | `value`, fitting `element_type` | Every element is at least / at most `value`. |
| `field_values` | `field_bits` (1, 2, 4 or 8); `values`, strictly increasing, each below 2^`field_bits` | Every `field_bits`-wide field of every element, starting at the least significant bit, holds one of `values`. |

```json
{
  "tensor_properties": [
    {"object": "kv_indices", "element_type": "s32", "property": "lower_bound", "value": 0},
    {"object": "kv_indices", "element_type": "s32", "property": "upper_bound", "value": 1023},
    {"object": "E.metadata", "element_type": "u64", "property": "field_values",
     "field_bits": 4, "values": [0, 4, 8, 9, 12, 13, 14]}
  ]
}
```

Repeated records of one object combine: bounds to the tightest (contradictory bounds
make the input invalid), `field_values` by intersection with one `field_bits` (an empty
intersection is invalid), and `injective_within_rows` records must agree. Field values
are not checked against bounds; a contradiction between them is not detected.

Properties are trusted, not checked. An object with properties is read-only input for
the launch: a write to it makes the input invalid. Element values stay unknown; the
analysis uses only the properties:

- A load of one whole, aligned element yields an unknown value within the bounds, and
  an integer comparison the bounds decide (such as a `-1` sentinel test of a
  nonnegative index) takes its decided outcome. A scalar load of the element's low-order
  bytes at its address yields the same element when every value within the bounds fits the load's type (an
  `s64` index in `[0, 31]` read by `ld.b32`). Other loads are plain unknown values.
- With `field_values`, the fields of a byte loaded from the object range over `values`
  (over every value for an undeclared object) when deciding whether an instruction can
  reach undefined behavior, such as `tcgen05.mma.sp` sparsity metadata
  ([output-json.md](output-json.md#undefined-behavior)). Declare the values the
  object's producer can generate; the example above is what the CUTLASS
  structured-sparse compressor (`SM90StructuredSparseCompressor`, also used for SM100)
  writes.
- A loaded element, or a masked, shifted or clamped function of one element, can be an
  address offset term ([address model](assumptions.md#address-invariants)). An
  `injective` or `injective_within_rows` object lets the race and equivalence checks
  treat different elements as different values: CTAs that read-modify-write
  `state[idx[cta]]` are race-free when `idx` is injective and the slot arithmetic cannot
  overflow. 32-bit arithmetic without an upper bound may wrap, leaving the offset unknown.

Results list the properties under `frontend_assumptions.tensor_properties` and the
source lines they decided under `frontend_assumptions.tensor_property_decisions`, and
set `assumption_dependent`.

## Allocation alignments

Each record has `object`, `base_alignment_bytes` (a power of two from 1 to 2^40) and
an optional nonempty `note`. The object's base address is a multiple of
`base_alignment_bytes`, for example the 256 bytes that `cudaMalloc` and the PyTorch
caching allocator guarantee.

```json
{
  "allocation_alignments": [
    {"object": "out", "base_alignment_bytes": 256, "note": "cudaMalloc"}
  ]
}
```

`object` must name an input object (a pointer or `tensor_map` declaration's object, a
`tma_descriptors` object or a pointer-array entry object) and may be listed once.
Unlisted objects have an unknown base address. The alignment is trusted, not checked;
the analysis uses the low address bits it fixes, for example to decide a test of
`(out | src) & 15` or to check a bulk reduction for 16-byte alignment.

## Tensor-map descriptors

A descriptor identifies its ABI location with `parameter` and optional `offset`.
Missing metadata can leave a transfer `unsupported`, and an accepted descriptor does not
imply that every associated PTX operation or layout is supported.

| Field | Meaning |
| --- | --- |
| `object` | Named global storage |
| `element_type` | `f16`, `bf16`, `f32`, `tf32`, `f64`, `u8`, `s8`, `u16`, `s16`, `u32`, `s32`, `u64`, `s64`, `e4m3`, `e5m2`, `16u4_align16b` or `16u4_align8b` |
| `rank` | Tensor rank, 1 through 5; vector fields must match it |
| `base_byte_offset` | Nonnegative byte offset in the storage |
| `global_shape`, `box_shape` | Global dimensions and transfer-box dimensions |
| `coordinate_strides_bytes` | Byte strides for all coordinates |
| `global_strides_bytes` | Alternative outer-dimension strides (rank minus one entries); mutually exclusive with `coordinate_strides_bytes` |
| `element_strides` | Per-dimension element steps |
| `swizzle` | `none`, `32B`, `64B`, `128B`, `128B_atom32B` or `128B_atom64B` |
| `interleave` | `none`, `16B` or `32B` |
| `oob_fill` | `zero` or `nan` |

Packed element formats have additional stride constraints.

### im2col tensor maps

`load_mode` is `tile` (default) or `im2col`. An im2col map (`cuTensorMapEncodeIm2col`)
has no `box_shape` and requires all of the following, which a tile-mode map rejects:

| Field | Meaning |
| --- | --- |
| `pixel_box_lower_corner`, `pixel_box_upper_corner` | Bounding-box corners: one to three signed 16-bit values, one per spatial dimension in order W, H, D |
| `channels_per_pixel` | Positive channel count per pixel |
| `pixels_per_column` | Positive pixel count per column |

### Device-built tensor maps

A kernel may build a tensor map itself: it writes a 128-byte template into shared memory
and patches the global fields with `tensormap.replace` (for example Triton's
`tl.make_tensor_descriptor`). The template's encoding is undocumented, so a
`tma_descriptors` entry states its structural fields, keyed by the template bytes:

```json
{"device_template_hex": "<256 hex digits: the 128 template bytes in memory order>",
 "element_type": "f16", "box_shape": [64, 128], "element_strides": [1, 1],
 "swizzle": "128B", "interleave": "none", "oob_fill": "zero", "note": "evidence"}
```

- Such an entry has exactly these fields, with optional `rank` and `note`; it has no
  `parameter`, `offset`, `object` or global field. Every structural field is required.
- `device_template_hex` is 256 hexadecimal digits (whitespace ignored, case-insensitive).
- `element_type` is a tile-mode type other than `16u4_*`; `swizzle` is `none`, `32B`,
  `64B` or `128B`; `interleave` is `none`. `box_shape` and `element_strides` have one to
  five positive entries and equal length; `rank`, when given, equals that length.
- The entry applies to a shared-memory tensor map only when its 128 bytes at the first
  `tensormap.replace` equal `device_template_hex` exactly.
- The kernel's replaces must set the global address, every global dimension and every
  outer stride of the map's rank; otherwise the transfer reports `missing_tma_descriptor`.

## Branch choices

Each record has a unique one-based PTX `line` and `taken` (`true` or `false`), or
`taken: "random"` with a nonnegative integer `seed` (a Boolean choice takes no seed),
and an optional nonempty `note`.

A choice decides only visits where the branch predicate is not statically known; on a
visit where it is known (for example a loop guard fixed on the first iteration), the
analysis follows the predicate. Choices restrict the analyzed executions; they do not
prove branch conditions. For data-dependent control without explicit choices, see the
opt-in Representative branches and Bounded computation loops
[assumptions](assumptions.md#representative-branches), both disabled by default;
neither forces polling waits to complete.

## Assumptions

`assumptions` holds named Boolean overrides. Unspecified keys use the
[repository defaults](../config/default-assumptions.json); unknown names and non-Boolean
values are rejected. CLI `--assume` / `--no-assume` and Python `verify(..., assumptions=)`
override the same keys for one run ([invocation overrides](assumptions.md#invocation-overrides)).
[assumptions.md](assumptions.md) describes each key's scope and limits.

| Key | Default |
| --- | --- |
| [`duplicate_tma_store_benign`](assumptions.md#duplicate-tma-stores) | `false` |
| `representative_election` | `true` |
| `clc_always_fails` | `true` |
| [`representative_branches`](assumptions.md#representative-branches) | `false` |
| `bounded_computation_loops` | `false` |
| [`order_independent_atomics`](assumptions.md#order-independent-atomics) | `false` |
| [`floating_values_in_range`](assumptions.md#floating-values-stay-in-range) | `true` |

```json
{
  "assumptions": {"representative_branches": true, "bounded_computation_loops": true},
  "data_branch_loop_iterations": 4
}
```

The verifier does not establish assumptions, `address_invariants`, `tensor_properties`,
`pointer_arrays`, `shape_arrays`, `allocation_alignments` or declared extents; it trusts
them as stated, and its conclusions hold only when they are true for the analyzed launch.
