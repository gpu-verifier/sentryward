# Out-of-bounds checking

An input that declares how large its global objects are turns on an
out-of-bounds check. Without such a declaration the check is off, and the output
is byte-for-byte the same as before.

## Input

`extent_bytes` gives the size of a global object in bytes. The extent starts at
the object's base, and its value must be at least 1. The same field already
appears on `pointer_arrays` entries. It can be set in two places:

- on a `pointer` declaration, for the declared `object` (the field and its
  `pointer_out_of_bounds` code come from the declared-extent check in
  [input-json.md](input-json.md); this check widens it). If the declaration has
  no `object`, the extent applies to its own parameter's storage.
- on a `tma_descriptors` record, for that descriptor's `object`. Such a record
  must name its `object`.

If several statements give an extent for the same object, the smallest one
applies. The check is on exactly when at least one extent is declared. The CTA's
shared memory is then also checked when the window's size is known: each static
`.shared` object against its own declared size, and the dynamic region against
`launch.dynamic_shared_bytes`. The window is the static shared objects plus that
field. A kernel that uses an extern (dynamic) shared array needs the field: when
it is absent or 0 (its default), the window's size is unknown and shared memory
is not checked.

## Semantics

An access is out of bounds when, on a feasible path under the launch
configuration and input, some thread accesses a byte outside its object's
declared extent. Bytes below the base count as outside. Offsets are taken as
the hardware's 64-bit address arithmetic gives them (modulo 2^64, as a signed
offset), so a pointer moved down by a large unsigned constant is below its base.
For shared memory, the access must lie inside the static object that holds its
first byte, or inside the dynamic region (from the extern array's base, or from
the end of the static objects, to the end of the window). A first byte in no
object (below the window, in alignment padding, past the window, or outside the
32-bit shared address range) is outside. The check runs per executed
instruction instance, under the same concrete per-thread execution that the race
check uses.

| Access | Bytes checked |
| --- | --- |
| `ld`, `st`, `atom`, `red` (global, generic to global, shared) | The full access width, including vector width |
| `cp.async` | The `src-size` bytes it reads from global memory (nothing when `ignore-src` is set or `src-size` is 0), and the `cp-size` bytes it writes to shared memory |
| `cp.async.bulk`, `cp.reduce.async.bulk` | `size` bytes on each side |
| TMA tile with known coordinates | Every byte the transfer touches in global memory, after the hardware clips the box to the tensor map. Box elements outside the tensor map are zero-filled or skipped, so they are not errors. Shared bytes are checked against the window |
| TMA tile with symbolic coordinates | Counted as in bounds when the descriptor's whole tensor (`base_byte_offset + sum((global_shape[d]-1) * coordinate_strides_bytes[d]) + element_bytes`) fits inside the object's extent. Otherwise it is listed as unchecked |

Constant addresses are checked as each access is bound
(`Resources::CheckExtent`). Table-lookup addresses in class mode are checked at
the exact offset each CTA computes. In class mode, a member whose access is out
of bounds when its representative's is not gets a different slot outcome. It
therefore does not join the class, and it is lowered, and reported, on its own.

## Output

A violation produces `status: undefined_behavior` with reason
`pointer_out_of_bounds` (global memory) or `shared_out_of_bounds` (shared memory). A diagnostic of this kind decides the result even
when other diagnostics come before it. Its `details` field holds:

- `space`: `global` or `shared`;
- `object`: the allocation object; for shared memory, the static object's
  symbol, the extern array's symbol (`dynamic_shared` when the kernel declares
  none), or `shared_window` when the first byte is in no object;
- `object_base` (shared memory only): the object's offset in the window;
- `bytes` and `extent_bytes`;
- the PTX line, the instruction, the occurrence count and the actor ranges, like
  every lowering diagnostic;
- `witness`: the first violating instance found. It gives `offset` (the access's
  first byte relative to the object's base, or to the window's start for
  `shared_window`; it may be negative), `cta`,
  `thread` (`[x, y, z]` within the block), `warp`, `lane`, and `occurrence` (the
  thread's visit count of that instruction, that is, the loop iteration).

Diagnostics that share a code, a message and details but have different
witnesses are merged into one diagnostic, which keeps the first witness.

`frontend_assumptions.allocation_extents` appears only when extents are
declared. It holds:

- `objects`: the declared extents;
- `shared_window_bytes`: the checked window, or `null` when shared memory is not
  checked;
- `unchecked_addresses`: for each object, the number of address bindings whose
  value the check could not decide. These are data-dependent, abstract
  (`tensor_properties`), value-derived or unresolved addresses, and TMA regions
  outside the condition above.

If `unchecked_addresses` is empty and no out-of-bounds diagnostic was reported,
every access was checked and found in bounds. Otherwise the out-of-bounds
question has no verdict.

## Limits

- A data-dependent index (for example a gather through a tensor) gives no
  out-of-bounds verdict; it is counted in `unchecked_addresses`.
- Some failures still give a different result. A `cp.async` with a
  data-dependent `src-size` whose largest possible read would be out of bounds
  is refused as `async_copy_source_control_not_static`, not reported as a
  violation. A run that is refused for another reason (`event_view_incomplete`)
  and reports no out-of-bounds diagnostic has no out-of-bounds verdict: the
  refused instruction instances were not checked.
- Accesses to local memory, parameter space, constant space and Tensor Memory
  are not checked. A raw numeric address that no declaration or record ties to
  an object is not checked either.
- A launch that really passes no dynamic shared memory to a kernel that uses its
  extern array cannot be told apart from an omitted `dynamic_shared_bytes`, so
  its shared accesses are not checked.
- A shared address carries no provenance: the window offset does not say which
  symbol it was computed from. An overrun that lands wholly inside the next
  object counts as an access to that object and is not reported. An access that
  crosses an object's end, or lands in padding or outside the window, is.
- An address whose computation leaves the 64-bit range on the way (for example
  adding 2^64 - 8 and then 16) is refused as `integer_range`, as it is without
  extents. Vector atomics (`atom.v4.f32`, `red.v2.f16x2`) are refused as
  `atomic_add_memory_semantics_unsupported`, as they are without extents. Such
  runs have no out-of-bounds verdict.
- The extent is trusted as given. A smaller extent than the real allocation
  makes false reports; a larger one hides real violations.
