# Configurable assumptions

These assumptions can be enabled or disabled to select the behavior analyzed by
the verifier. The pool is defined in [config/assumption-pool.json](../config/assumption-pool.json);
defaults are maintained in [config/default-assumptions.json](../config/default-assumptions.json).
Some premises of the model are fixed; they are described first.

## Invocation overrides

Persisted choices belong in the kernel input `assumptions` object. For one run,
`--assume KEY` / `--no-assume KEY` (accepted by `sentryward` and by the native
`sentryward-ptx`) and Python `verify(..., assumptions={...})` override those keys.
Defaults apply first, then the input file, then these overrides. With `sentryward`
each key may appear only once among the `--assume` and `--no-assume` flags.
`sentryward --list-assumptions` prints the accepted keys and the repository
defaults as JSON and does not require a PTX file.

Every result lists all assumptions in `assumptions`, each with `key`, `label`,
`enabled` and `triggered`: `true` when the run used the assumption, `false` when it
did not (always `false` for a disabled assumption), and `null` when its use was not
measured, for example because the analysis stopped first. `assumption_dependent` is
true whenever any assumption is enabled, which includes the defaults. When the
analysis stops at a construct that needs a disabled assumption, the diagnostic code
is `assumption_required_<key>` and `assumption_hints` suggests enabling that key
([output-json.md](output-json.md#additional-fields)).

## Fixed premises

These premises are not configurable.

Immediate visibility is a fixed premise of the model. Weak-memory behavior is
not analyzed.

TMEM completion follows our reading of the PTX documentation (tcgen05 memory
consistency). A `tcgen05.ld` delivers its registers to true register
dependencies, but its TMEM read completes only at `tcgen05.wait::ld`; using the
loaded registers does not order the read before later memory operations,
releases or deallocation. From the same warp, `tcgen05.ld`/`tcgen05.st` pairs
(ld then st, st then ld, st then st) access TMEM in issue order.

CTA barriers without a thread count follow the PTX ISA (`bar`, `barrier`;
`exit`): `bar.sync`, `barrier.sync` and `bar.red` wait only for the non-exited
threads of the CTA, and a barrier that waits only on exited threads is released.
When every use of a barrier in a CTA has this form, a thread that arrives fewer
times than the others must end at `ret` or `exit`, and the synchronization check
proves that it can exit before the next phase it skips completes (an exit gate).
Exiting releases nothing: the thread's accesses after its last arrival and its
pending asynchronous copies stay unordered with the accesses after the barrier.
If that phase's completion is ordered before the thread's exit, the kernel
deadlocks (`not_wellsynced`, diagnostic `exit_gate_unsatisfiable`). If it is
ordered only before the exit of a thread gated on another barrier, and the
analyzed execution does not let every gated thread exit first, the result is
`unsupported` (diagnostic `exit_gate_order_unproven`). A barrier also used with
a thread count or by `bar.arrive` keeps its counts: there, an exited thread
never counts as arrived.

The value analysis models `cvt.{rz,rp}{.satfinite}.ue8m0x2` from `.f32` or
`.bf16x2` by the reference conversion in CUDA 13.2 `cuda_fp8.hpp`
(`__nv_cvt_float_to_e8m0`, `__nv_cvt_bfloat16raw_to_e8m0`), because the PTX ISA
does not state the bit rule. The sign is ignored. `.rz` keeps the biased
exponent. `.rp` first rounds |x| up to bf16, then up to a power of two: the
exponent is incremented when the bf16 mantissa is nonzero and
2^-127 < |x| < infinity. NaN gives 0xFF, and `.satfinite` turns a non-NaN 0xFF into 0xFE.

An MMA whose A operand is in Tensor Memory and whose data path has several lane
groups (`.cta_group::2` M=128 with dense A, and `.ws` M=64 and M=32; PTX layouts
B, E and G) is modeled as one A copy per lane group: lane group s reads A from
its own lanes and multiplies it into D columns `[s·N/g, (s+1)·N/g)` of g lane
groups. The copies need not be equal. The PTX ISA does not state where a lane
group reads A; this follows CUTLASS's duplicated TMEM-A allocation
(`UMMA::TmemAllocMode::Duplicated`). Likewise, for `tcgen05.cp.64x128b`, TMEM
lane L receives source row L mod 64 with `.warpx2::02_13` and row
32·⌊L/64⌋ + L mod 32 with `.warpx2::01_23`, following CUTLASS
`SM100_UTCCP_2x64dp128bitlw0213` / `…lw0123`, since the ISA does not say which
half each warp pair receives.

`%smid` is modeled for the target device, an NVIDIA B200 (148 SMs), when it
reaches only memory addresses (through `mov`, `cvt`, `add`, `sub`, `shl`, `mul`
and `mad`). If two CTAs of the launch can use one SM under the B200's
shared-memory, thread and CTA-per-SM limits, or the grid has more CTAs than fit
at once, every CTA is placed on SM 0, so slots indexed by `%smid` are shared and
race-checked. Otherwise `%smid` is the linear CTA index. Registers and tensor
memory are not counted, so co-residency is assumed whenever the counted limits
allow it. Any other use of `%smid` leaves its value unknown.

### Merged forward branches

A conditional forward branch whose predicate the input does not determine, for
example because it depends on tensor data, is merged when it skips a
straight-line block that contains only register computation, reads of
parameter, local or constant memory, and `tcgen05.ld`, `tcgen05.st` and
`tcgen05.wait`, and whose written registers are not used outside the block. The
block is then analyzed as executed on both paths, which over-approximates the
path that skips it.

- A block with tcgen05 operations also needs a provably warp-uniform predicate,
  for example one computed from constants and a full-warp `vote.sync`. If a
  tcgen05 operation that the block could order is pending at the branch, the
  result is `unsupported` (diagnostic `two_arm_merge_pending_tcgen05`).
- After the join, each register the block writes takes the block's value where
  the branch is not taken and its earlier value where it is. A `tcgen05.st` in
  the block must store back values read by a `tcgen05.ld` of the same cells
  earlier in the block, with no `tcgen05.st` in between; otherwise the result is
  `unsupported` (diagnostic `two_arm_merge_values`).

A forward region of register computation and parameter, local or constant reads
is skipped when the input does not determine its branch, and the value analysis
if-converts it exactly: each register it writes becomes a selection of its
per-path values. If ordinary execution stops at such a branch, the region may
also have several arms (if-else, nested ifs) up to one join, inline-asm blocks
that declare only their own temporaries, and `st.local` stores to one of the
thread's own `.local` arrays (at most 64 element slots) whose offsets are proved
to be aligned accesses inside the array. Warp-level operations (`shfl`, `vote`,
`elect`, `match`, `activemask`, `redux`, `mma`) are never skipped. Local or
constant reads in the region, carry arithmetic, an unproven local store, and a
register read without an earlier value on a path where the region does not
assign it give `unsupported` (diagnostics `lifted_region_*`, or
`missing_definition` after the join).

A data-dependent branch that is neither merged nor skipped is unsupported unless a branch
choice or a representative-control assumption, such as
[Representative branches](#representative-branches), decides it.

### Same-value writes

Two unordered writes of the same bytes are a data race in the PTX memory model
(PTX ISA 8.7.1). This is a fixed rule, not an assumption: such a pair is not
reported as a race when the value analysis proves that both writes store the
same bytes. It applies when both writes:

- are plain (non-atomic) writes through the generic proxy: `st` (not
  `st.async`, `st.bulk` or `st.mmio`), `stmatrix`, or a non-bulk `cp.async`;
- cover exactly the same bytes with the same width (uniform-size, PTX ISA 8.7.2).

Read/write pairs are always checked. Partially overlapping writes are a
mixed-size race, for which the memory model gives no axioms; they stay races.
Asynchronous-proxy writes are not covered; duplicate TMA stores have their own
[assumption](#duplicate-tma-stores).

`race_free` therefore means: every pair of conflicting accesses is ordered,
except unordered write pairs of this kind whose stored bytes are proven equal.

Bytes are equal when they are copies of the same bytes or the stored values are
equal: the same value, constant or launch parameter, loads of the same input
bytes or the same stored value, loads of unwritten storage at equal addresses,
or the same operation on equal operands; `shfl` resolves to the source thread's
value.
Approximate instructions such as `ex2.approx` count as the same operation: their
results are taken to be a function of the operands. The only algebraic rewrite
is swapping the operands of a single `add`, `mul`, `min` or `max` on integers or
f16, bf16 or f32, and of `and`, `or` and `xor`; for floating point either order
gives a permitted result, since a NaN result is an unspecified NaN (PTX ISA
9.7.3, 9.7.4). f64 forms are not swapped, since PTX propagates double-precision
NaN payloads. No reassociation is used.

The proof is sound: read/write races are still reported, so every read is
ordered after all writes it can observe; happens-before is acyclic, so each
compared value depends only on writes already proven equal; and with equal bytes
the coherence order of the writes does not matter.

Results:

- All pairs proven: `race_free`, or the equivalence result when a reference is
  given. Each pair of write sites (per CTA) is a warning with code
  `same-value-writes`, counted in `warning_count`.
- A write whose bytes are not proven equal: `potential_race` with diagnostic
  `same_value_writes_unproven`; the witness pairs it with an unordered write of
  the same bytes.
- Pairs not decided, because the value analysis was not requested, stopped
  first, or reached the equality proof's bounds (reason
  `stored_value_equality_limit_exceeded`): `potential_race` with diagnostic
  `same_value_writes_unchecked`. Without the value analysis this applies even to
  writes of equal constants. A time or memory budget that stops the value
  analysis first reports the synchronization check as incomplete.

The `sentryward` CLI and Python API always run the value analysis, with or
without a reference. A warning is counted once for every CTA (or cluster) in
which its write pair occurs.

## Floating values stay in range

Configuration key: `floating_values_in_range` (default `true`).

This premise belongs to the numerical (equivalence) model, which treats floating
values as ideal reals ([reference binding](reference-binding-json.md#equivalence-contract)).
Where that model treats a value of an IEEE type T (`f16`, `bf16`, `f32`, `f64`)
as a finite real, it assumes |x| <= MAX_T, the largest finite value of T. A
finite hardware result always satisfies this; only an unrounded ideal value can
leave the range, where IEEE arithmetic would have overflowed to an infinity.

The comparison uses the premise in one place: in a `Maximum` (`Minimum`) of
type T with at least one operand known to be finite, an operand that is the
constant -MAX_T (+MAX_T) cannot decide the result and is dropped. Example: a
running maximum clamped from below by -FLT_MAX before it is used as an exponent
pivot (`max.f32 m, x, 0fFF7FFFFF`). It adds no bound on inputs, no finiteness of
any value and no other algebra. When the other operand's value set already
excludes NaN and stays within range, the constant is dropped without the premise.

- **Enabled:** drop such operands. `triggered` is `true` when the comparison
  dropped one, `false` when it imported every output family without a drop, and
  `null` when it did not run or stopped early.
- **Disabled:** keep them. An equality that depends on the premise is then not
  proven.

## Duplicate TMA stores

Configuration key: `duplicate_tma_store_benign` (default `false`).

Many kernels issue duplicate stores to avoid coordination overhead, for example
one warp in which every lane issues the same TMA store. These unordered,
overlapping writes are races in the model. This assumption treats matching
duplicate TMA stores issued by different lanes of the same warp as benign: same
PTX instruction, same visit of it and same copy footprint, in tile or im2col
mode. Equality of the stored values is assumed, not proved. Stores whose
footprints differ, stores from different warps, and every other access to the
bytes are checked as usual.

- **Enabled:** report each matching pair of unordered stores as a warning
  with code `duplicate-tma-store`, counted in `warning_count`, and continue
  checking with all accesses retained. A complete check with no remaining race
  returns `race_free` (or the equivalence result) with the warnings.
  `triggered` is `true` when at least one pair was reported as a warning instead
  of a race, `false` when none was, and `null` when the memory check did not
  record its findings.
- **Disabled (default):** these writes are races (`potential_race`).

## Representative election

Configuration key: `representative_election` (default `true`).

Assume that analyzing one representative election outcome is sufficient. Choose
lane 0 when it participates; otherwise choose the lowest-numbered participating
lane.

- **Enabled:** analyze that elected lane's execution.
- **Disabled:** report election instructions as unsupported, with a suggestion
  to enable Representative election.

## Failed launch cancellation

Configuration key: `clc_always_fails` (default `true`).

Assume that every cluster launch cancellation (CLC) request fails. A CTA therefore
does not acquire additional work from a canceled launch.

- **Enabled:** analyze the failed-request path.
- **Disabled:** report CLC instructions as unsupported, with a suggestion to
  enable Failed launch cancellation.

## Representative branches

Configuration key: `representative_branches` (default `false`).

When exact execution cannot determine an ordinary structured if/else, select the
PTX branch's fallthrough edge every time. This is not necessarily the source
language's else arm. Unknown guards on ordinary non-control instructions execute
the instruction. Predicated `ret`, `exit` and `trap` are classified like
conditional branches. Known predicates, explicit user choices and
[merged forward branches](#merged-forward-branches) take precedence.
Assertion-failing paths are not silently avoided.

The branch must be a reconverging if/else, separate from loop continuation,
exit, break and continue control; being inside a loop does not make an if/else a
loop test. This assumption cannot bound loops or complete polling waits.

## Bounded computation loops

Configuration key: `bounded_computation_loops` (default `false`).
The `data_branch_loop_iterations` input field is an optional positive
integer, default `4`; it does not enable the assumption by itself.

For a recognized computation loop whose continuation test remains unknown, execute
the specified number of body iterations. Counts are per lane and per loop
invocation, reset on re-entry, and independent for nested loops. Known exits,
breaks and returns still take effect. Ordinary if/else requires the separate
Representative branches assumption.

Supported forms are single-latch, counter-based pre-test and post-test loops. A
loop with another exit that polls memory is not a computation loop, nor is an
array scan with data-dependent termination. Recognized polling waits keep their
wait handling; unmodeled polling, irreducible control, multiple latches, unknown
break/continue and unclassified loops remain unsupported rather than receiving a
guessed bound.

Both this assumption and Representative branches are last resorts after exact
execution. Their decisions are recorded under
`frontend_assumptions.data_branch_decisions`
([output-json.md](output-json.md#additional-fields)). A result covers the
selected execution paths; these assumptions do not establish all-path
correctness.

## Order-independent atomics

Configuration key: `order_independent_atomics` (default `false`).

Assume that the kernel is correct for every order in which concurrent atomics
(`atom`, `red`) on the same element take effect. Each atomic is then one
indivisible read-modify-write of its 2-, 4- or 8-byte element, complete before
the thread's next instruction; a packed half pair (`.f16x2`, `.bf16x2`) is one
4-byte element. Two atomics on the same element do not race when their scopes
include both threads: `.gpu` and `.sys` include every thread, `.cta` only threads
of the same CTA. `.cluster` is treated as `.cta`. An atomic and an ordinary
access to the same bytes race unless ordered.

Concurrent atomics are not data races, so results that depend on their order are
not reported: a floating-point sum that differs between runs, the value a
concurrent `exch` or `cas` leaves behind, or the order of tickets. Some
simplifications can only report more races: memory-order qualifiers
(`.acquire`, `.release`) add no ordering, `ld.acquire`/`ld.relaxed` count as
ordinary accesses, and returned values are unknown, so a branch on one needs the
data or Representative branches. Vector, 128-bit and `.async` forms of `atom`
and `red`, `multimem` and surface reductions remain unsupported.

The TMA tensor reduction `cp.reduce.async.bulk.tensor` also needs the
assumption: concurrent reductions of one element, such as split-K partial sums,
have an order-dependent floating-point result. Under it, each destination
segment is one atomic write at `.gpu` scope; two such writes do not race only
when they cover the same bytes. The bulk reduction `cp.reduce.async.bulk` (to
global from `shared::cta`) is analyzed without the assumption, each element as
one atomic read-modify-write at the instruction's scope; its value model is
described under [equivalence checking](reference-binding-json.md#equivalence-contract).

Integer `max`/`min` (`u32`, `u64`, `s32`, `s64`) and `and`/`or`/`xor` (`b32`,
`b64`) need no assumption when every `atom` and `red` of the kernel uses that one
operation and type and no returned old value is read. They are analyzed as
indivisible accesses either way and are not counted as uses.

Under the assumption, the usual emulation of a floating-point atomic maximum
(minimum) by a signed integer `max` (`min`) for a nonnegative payload and an
unsigned `min` (`max`) for a negative one, at the same address with the same
payload register, is read as one floating-point maximum (minimum); a NaN payload
is outside this reading.

- **Enabled:** analyze `atom`/`red` and TMA tensor reductions as atomic accesses.
  Executed atomics that use the assumption are counted under
  `frontend_assumptions.atomic_uses`; `triggered` is `true` when that count is
  positive.
- **Disabled:** the first executed atomic that needs the assumption stops the
  analysis with result `unsupported`, diagnostic
  `assumption_required_order_independent_atomics`, and an `assumption_hints`
  entry.

## Address invariants

Input key: `address_invariants` (optional array; default `[]`).

Unlike the switches above, address invariants are not on/off flags. They are trusted
facts about runtime address values that the symbolic address model may use to
prove two memory accesses disjoint. The verifier does not check them. If an
invariant is false for the analyzed execution, a real race may be reported as
safe. Any nonempty set sets the output flag `assumption_dependent` to true.

### How the address model uses them

Each address is an allocation plus an affine offset in runtime values; repeated
uses of one value share one atom. Accesses in different known memory spaces, or
in different named allocations of one space, are disjoint without invariants;
allocations sharing an alias scope, `generic` addresses and unresolved
allocations are not separated. For two accesses in the same allocation with
symbolic offsets, the model asks Z3 whether the byte ranges can intersect under
the invariants, and treats them as disjoint only if Z3 proves they cannot.
Otherwise the pair stays unresolved, and the reason includes a candidate
valuation when one exists. Without invariants, and in builds configured with
`-DSENTRYWARD_WITH_Z3=OFF`, such pairs stay unresolved.

### Invariant forms

Each array entry is an object of one of these forms:

| Form | Meaning |
| --- | --- |
| `{"term": T, "lower_bound": L, "upper_bound": U, "multiple_of": M}` | `L <= T <= U` and `T` is divisible by `M` (a positive integer). At least one of the three fields is required; bounds are inclusive. |
| `{"joint_injective": ["r", "s", ...]}` | For different ground arguments, at least one of the named tables gives different results. |
| `{"distinct_allocations": ["A", "B", ...]}` | The named allocations are pairwise distinct storage. |

Unknown fields, empty names, empty ranges and contradictory term bounds make the
input invalid.

`T` is a scalar expression:

- an integer;
- `{"operator": "param", "symbol": "PAGE"}`: an immutable runtime scalar;
- `{"operator": "gather", "symbol": "pages", "args": [3]}`: a table lookup with
  integer arguments;
- `add`, `sub`, `mul` or `neg` with an `operands` array.

A product of two non-constant operands becomes its own atom with no assumed
value; a term that names that product can still bound it.

Allocation names in `distinct_allocations` are binding allocation names (for
example `epilogue.tensormaps`), or symbolic targets of runtime tensor maps. A
TMA transfer whose tensor map's global address is unknown reads
`tensor_map_target(<location>+<offset>)`, where the location and offset identify
where the tensor map is stored. Unresolved-pair diagnostics print these names.
Two tensor-map targets are never assumed equal or distinct without an
invariant.

Example: the tensor read through one tensor map does not alias a workspace:

```json
{"address_invariants": [
  {"distinct_allocations": ["tensor_map_target(input.arg0.1184+0)", "epilogue.tensormaps"]}
]}
```

Bounds and injectivity of the elements of an input object, such as a page table,
are stated as [tensor properties](input-json.md#tensor-properties). An entry of
any other form, such as a `{"gather": ...}` bound, is rejected.

An address or TMA coordinate that is affine in elements of an input object with
tensor properties names each element as
`{"operator": "gather", "symbol": "tensor_property:<object>:<element_type>", "args": [B]}`,
where `B` is the element's byte offset in the object. A non-affine function of
one element with constants (for example `x & 0xffffff`, `x >> 24` or
`min(x, n)`) appears as a `tensor_property_function:...` atom with bounds
`lower` and `upper`; it is never injective. Equal atoms are equal values;
distinct atoms are independent within their bounds. Term and `joint_injective`
invariants can name the element symbols:

```json
{"address_invariants": [
  {"term": {"operator": "gather", "symbol": "tensor_property:kv_indices:s32", "args": [0]}, "upper_bound": 15},
  {"joint_injective": ["tensor_property:row_idx:s32", "tensor_property:col_idx:s32"]}
]}
```
