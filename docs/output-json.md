# Verification output (`output.json`)

The CLI writes one JSON object to stdout and Python verify returns the same
structure; save it as `output.json` if a file is needed. `result` is one of 16
categories; `checks` and `diagnostics` explain the conclusion.

## JSON structure

The CLI writes one JSON object to stdout by default; Python `verify` returns the
same structure. `--output PATH` writes that object to a file. `--format summary`
prints a compact text listing of `result`, `checks`, diagnostics, and warning
counts on stdout; the JSON object is unchanged, and `--output` still stores it.
`summarize(result)` returns the same listing from Python.

An abbreviated successful result:

```json
{
  "result": "verified",
  "checks": {
    "synchronization": "passed",
    "equivalence": "passed"
  },
  "diagnostics": [],
  "warnings": [],
  "warning_count": 0,
  "warning_samples_truncated": false,
  "evidence": {"races": [], "race_count": 0, "race_samples_truncated": false},
  "internal": {}
}
```

There are two public checks. `synchronization` covers synchronization, memory
race freedom and resource lifecycles; `equivalence` compares the kernel with its
reference. `result` names the cause of the conclusion and `checks` shows how far
each check got. Read the conclusion only from these two fields.

`diagnostics` is an array. Each entry has a `code` (the concrete cause), a
`stage` (`input`, `synchronization`, `equivalence` or `pipeline`), optionally a
readable `message`, and `details` with operands, source sites, limits and other
evidence; `details.internal_stage` names the internal step when it differs from
the stage. Building the value view belongs to the `equivalence` stage even when
it runs before the synchronization check finishes, so a timeout there reports
stage `equivalence` while `checks.synchronization` is `not_run`. Read every
diagnostic, not only the first. Some are informational, so a nonempty array is
not itself a failure.

`warnings` holds structured warning samples; it is not a result category.
`warning_count` counts all recorded warnings and can exceed the number of
samples; `warning_samples_truncated` marks omitted samples. A run that stops
early may report `warnings_complete`: `false` means collection did not complete,
so zero samples is not evidence of no warnings. Early failures may omit the
count and sample fields; absence is not zero.

- `same-value-writes`: unordered writes of exactly the same bytes whose stored
  values were proved equal; such writes do not race
  ([Same-value writes](assumptions.md#same-value-writes)). There is one warning
  per pair of write sites and CTA. When the values are not proved equal, or not
  decided, the pair is a `potential_race` with diagnostic
  `same_value_writes_unproven` or `same_value_writes_unchecked`.
- `duplicate-tma-store`: a pair of unordered, matching same-warp TMA stores
  reported as a warning instead of a race under
  [Duplicate TMA stores](assumptions.md#duplicate-tma-stores) (disabled by
  default). That assumption's `triggered` is `true` exactly when such a pair was
  reported.

`evidence` holds witnesses and their counts. Once the memory analysis has run it
contains `races`, `race_count` and `race_samples_truncated`, also on passing
runs. A failed synchronization check adds its witnesses, such as
`failed_required_orders` (with count and truncation fields) or a synchronization
`counterexample` with its `rejection` and the events involved. An access pair the
memory analysis could not decide appears as `unsupported_memory_pair`; a
`not_equivalent` result adds `equivalence_counterexample`. See
[race witnesses](#race-witnesses) and
[equivalence counterexamples](#equivalence-counterexamples).

`internal` holds analysis details, receipts, statistics and timings. It is not a
stable interface.

Barrier arrivals that no operation of the launch waits on order nothing; the
synchronization check removes them (listed in
`internal.eliminated_synchronization`). An eliminated mbarrier arrival must
still follow the barrier's initialization
(`barrier_initialization_before_use_not_proven`) and precede its invalidation.

## Categories

| result | Meaning |
| --- | --- |
| verified | Equal domains and equal values on that domain proved for every requested output; whole-kernel scope also requires the synchronization check to pass. |
| race_free | The synchronization check passed and no reference was supplied, so equivalence checking was skipped (diagnostic `reference_expression_not_supplied`; printed as `race_free (equivalence checking skipped)`). Same-value writes are still proved equal; the scalar fold and its checks, among them `sparse_metadata_invalid`, do not run. |
| not_wellsynced | A required synchronization or order relation is violated. |
| potential_race | Candidate conflicting memory accesses lack a proved order. |
| invalid_lifecycle | An allocation, barrier or other resource lifecycle constraint is violated. |
| undefined_behavior | An executed instruction can reach behavior the PTX ISA leaves undefined, for a value the input allows; the diagnostic gives a witness (see [Undefined behavior](#undefined-behavior)). Equivalence is not checked. |
| equivalence_not_proven | Equal domains and equal values could not be proved; this is not a counterexample. |
| not_equivalent | A counterexample was certified: at an input the kernel input allows, the kernel's and the reference's values of an output element differ (see [Equivalence counterexamples](#equivalence-counterexamples)). |
| unsupported | A required operation, layout, address model, expression or representation is unsupported. |
| invalid_input | Malformed PTX, configuration or mapping, or an invalid invocation. |
| missing_input | A required file is absent, or a reference is incomplete (its function or binding is missing). A run without any reference skips equivalence checking instead. |
| timeout | The configured time budget expired. |
| memory_budget_exceeded | The process memory budget (configured or default) was exceeded. |
| analysis_budget_exceeded | An algorithm work, node, iteration or output-family budget was reached. |
| allocation_failed | An allocator reported failure; physical OOM is not inferred. |
| tool_failure | Process crash, invalid process output, I/O failure or unexpected implementation failure. |

The categories are maintained in
[config/result-categories.json](../config/result-categories.json).

## Checks

Each check is `passed`, `failed`, `incomplete`, `not_run` or `not_requested`.

| Check | Meaning |
| --- | --- |
| `synchronization` | `passed`: well synchronized, race free (unordered writes of the same bytes are allowed when their values are proved equal) and lifecycles valid. `failed`: not_wellsynced, potential_race or invalid_lifecycle. `incomplete`: started but did not finish, for example at an unsupported operation or an undecided access pair. `not_run`: verification stopped earlier, for example at invalid input, unsupported PTX or a timeout. |
| `equivalence` | `passed`: equivalence proved. `failed`: a counterexample was certified (`not_equivalent`). `incomplete`: ran without a proof (the value analysis stopped, a budget was reached or no proof was found). `not_run`: a prerequisite failed, an input is missing or the value analysis found undefined behavior. `not_requested`: no reference was given. |

Example: an equivalence timeout after a passed synchronization check reports
result=timeout, checks.synchronization=passed and checks.equivalence=incomplete.
A potential race stays potential_race when the reference is also missing;
equivalence is then not_run.

Branch choices (`branch_decisions` in input.json) restrict the analyzed
executions, so a result holds only for the supplied choices. No stable output
field repeats them; keep the input with its result.
`frontend_assumptions.data_branch_decisions` lists decisions made under
Representative branches or Bounded computation loops, not the supplied choices.
`frontend_assumptions.branch_choices_with_static_visits` (present only when
nonempty) lists the PTX lines of supplied choices that a statically known
predicate overrode on some visit.

Nested `definedness.status` and per-family proof receipts are not result
categories.

## Precedence

- A synchronization, lifecycle or race failure is the overall result. An
  equivalence outcome, `not_equivalent` included, becomes the result only after
  the synchronization check passes.
- Undefined behavior found by the value analysis is reported after the
  synchronization check passes, before any equivalence outcome, with or without
  a reference. The sparse-metadata check runs only when equivalence is checked
  (with a reference or a reported reference failure).
- Undefined behavior found while executing the kernel stops the
  analysis there, with or without a reference.
- A failed value analysis takes precedence over an incomplete or failed
  reference: the result is the value-analysis category (usually unsupported) and
  both causes appear in diagnostics. missing_input therefore means the missing
  input is the only obstacle found.
- verified requires every requested output family and same-domain equivalence;
  total definedness is reported separately; a family cap is
  analysis_budget_exceeded.
- A resource interruption keeps completed checkpoints in `checks`.

## Additional fields

Fields depend on how far verification progressed. A missing field is not proof
that a check passed, a count was zero or a resource was unused.

| Field | Meaning |
| --- | --- |
| `schema` | Report format identifier, such as `spverify.native-result/v1`; runs that stop early may report another identifier or none |
| `scope` | The operation performed, in `scope.operation`, such as `kernel_verification` |
| `assumptions` | Effective analysis assumptions: readable labels, stable keys, enabled flags and `triggered` (null means unmeasured). Do not substitute current defaults for saved results |
| `assumption_reporting` | How to read `triggered` in `assumptions` |
| `assumption_hints` | Present when the analysis stopped at a construct an assumption could cover: each hint gives `key`, `label`, `suggested_value` and `message`. A stop that needs a disabled assumption has diagnostic code `assumption_required_<key>` (for example `assumption_required_order_independent_atomics`, result unsupported) and one hint for that key |
| `assumption_dependent` | True when any assumption is enabled (so true under the defaults), or when `address_invariants` or `tensor_properties` are given; `assumptions[].triggered` shows which were used. Branch choices, pointer tables, shape arrays, pointer extents, `compare` marks and `allocation_alignments` do not set it |
| `frontend_assumptions` | Input-side premises applied and their use: `pointer_contract`, `shape_input_contract`, `pointer_array_contract`, `tensor_properties` with the lines they decided (`tensor_property_decisions`), `data_branch_decisions`, and the usage counts (`election_uses`, `clc_uses`, `representative_branch_uses`, `bounded_loop_uses`, `atomic_uses`, `assertion_uses`) from which `assumptions[].triggered` is derived |
| `verification_limitations` | Limitations that qualify a passed synchronization check |
| `pipeline_elapsed_seconds` | Time of the whole verification pipeline, in seconds |
| `elapsed_seconds` | Wall time, in seconds, of the whole call, or of a run stopped by its time or memory budget |
| `wellsync_timeout_seconds`, `whole_pipeline_timeout_seconds` | Time budgets of the synchronization check and of the whole pipeline; with Python verify and the CLI, the part of the total budget left after reference capture |
| `timeout_scope` | Which time budget expired: `whole_pipeline` or `wellsync` |
| `resource` | The budget or resource that stopped the run: `kind` (such as `time` or `memory`), `origin` (such as `configured_budget`, `default_budget`, `algorithm_budget` or `allocator`) and, where known, `limit` and `unit` |
| `peak_rss_mib` | Reported peak resident memory, in MiB |
| `rss_limit_mib` | Configured memory limit; null means none was given and the default budget applies (see [Resource limits](#resource-limits)) |

Timing and memory figures are producer-specific measurements; a single figure
need not include every nested subprocess.

## Equivalence and definedness

Equivalence requires the same domain and equal output values on that domain. It
does not require both functions to be defined for every input, so an
informational `total_definedness_not_proven` diagnostic can coexist with
`verified`. Proof receipts are under `internal.equivalence`; no separate
`equivalence.json` is produced. See the
[binding contract](reference-binding-json.md#equivalence-contract).

Reads of a verified `shape_arrays` table (a read-only input that the race-free,
memory-complete run proved the kernel never writes) are replaced by its declared
values on both sides, the kernel side included.

## Equivalence receipts

`internal.equivalence` is the comparison's own report. It is not a stable
interface, but these parts say what a conclusion relied on:

- `uncompared_outputs`: the objects declared `"compare": false`
  ([Uncompared outputs](input-json.md#uncompared-outputs)), with `object`,
  `allocation` and the `declaration` path. Their contents were not compared, so
  `verified` does not cover them.
- `branch_premises`: present when the input has `branch_decisions` and no
  decision was made under Representative branches or Bounded computation loops.
  The decided conditions are premises, so a proof holds exactly on the inputs on
  which every decided branch takes its chosen side. `status` is `applied`,
  `unavailable` (not every decided condition was captured; no premise is added)
  or `declined` (a condition could not be imported), with a `reason`. In an
  applied record, `unsplit_entries` counts conditions that add no premise.
- `counters`: usage counts of the comparison's rules (0 or missing means
  unused). Those that record a premise or a reading:
  - `range_premise_bounds_dropped`: -MAX_T (+MAX_T) operands dropped from a
    `Maximum` (`Minimum`) under
    [Floating values stay in range](assumptions.md#floating-values-stay-in-range);
    a positive count sets that assumption's `triggered`.
  - `range_bounds_proved`: the same operands dropped without the premise,
    because the other operands exclude NaN and stay within range.
  - `folded_constant_readings`: floating literals read as the exact real
    constant whose correctly rounded value they are, where the other side spells
    that constant exactly (for example the f32 literal of 1/3072 against a
    division by 3072); applied only when no other candidate rounds to the same
    literal.
  - `signed_floating_bit_readings`: bit casts of a floating value to a signed
    integer read as two's complement. Exact.
  - `wide_integer_byte_premises`: reads of narrow elements of an object whose
    `tensor_properties` bound a wider integer type within the narrow range.
    Exact under the declared bounds.
- `counterexample_probe`: statistics of the counterexample search. A decline is
  never a verdict.

## Equivalence counterexamples

The comparison evaluates both sides at a few output elements under a few
deterministic inputs that satisfy every input declaration. When both values are
defined and certainly different (disjoint outward-rounded enclosures of the
ideal-real values), the result is `not_equivalent` and `checks.equivalence` is
`failed`. The diagnostic code says how the difference was certified:

| Code | Meaning |
| --- | --- |
| `certified_counterexample` | The floating-point evaluation at the witness input also gives different outputs |
| `certified_safeguard_constant` | The ideal-real difference comes from an explicit safeguard constant of the kernel (such as an epsilon in a denominator): it vanishes when those constants are scaled down, and no idealizing reading or range premise was used |
| `certified_ideal_real` | The ideal-real values differ; the floating-point evaluation gives equal outputs or cannot decide |

Under `branch_decisions`, a witness is reported only when every captured decided
condition certainly takes its chosen side at the witness input on every dynamic
visit; none is reported when the conditions were not captured, or under
Representative branches or Bounded computation loops.

`evidence.equivalence_counterexample` holds the witness:

| Field | Meaning |
| --- | --- |
| `status` | `certified`, `certified_safeguard_constant` or `certified_ideal_real` |
| `family`, `output_element` | The output family and element that differ |
| `reference`, `kernel`, `relative_gap` | The two values as enclosures, and the relative gap between the ideal-real values |
| `inputs`, `repaired_inputs` | The input elements read (possibly truncated), and those redrawn so that every decided branch condition holds |
| `differs_in_floating`, `floating` | The floating-point evaluation (`yes`, `no` or `unknown`) and its values |
| `range_premise_checked` | Whether the witness input was checked against the [floating range premise](assumptions.md#floating-values-stay-in-range) where the comparison used it; an input that violates the premise is not a witness |
| `safeguard_certificate` | For `certified_safeguard_constant`: the certificate |
| `scope`, `scope_check` | The branch decisions in force and the check of their conditions at the witness input |

## Diagnostic details

Locations, operands, expressions, budgets and witnesses are in the diagnostic
payload, including `details`; keep them when summarizing a result. A missing
alignment proof is not a proven misalignment, and a potential race is an
unordered candidate access pair. A configured memory budget, an algorithm budget
and a failed allocation are distinct causes; allocation failure alone does not
establish physical out-of-memory.

## Undefined behavior

`undefined_behavior` is reported only for a reachable violation: an executed
instruction instance and a value its operand can hold under the input contract
that the PTX ISA leaves undefined. Where the verifier cannot decide whether a
value can violate the condition, the result stays `unsupported`. An undeclared
input value can hold any bit pattern, so declare the values the object's
producer can generate (for example `tensor_properties` `field_values`, see
[input-json.md](input-json.md#tensor-properties)).

`sparse_metadata_invalid` is checked by the scalar fold and so needs a reference
(see [Precedence](#precedence)); the frontend decides the other codes in every
run. PTX is followed strictly: a "must" or a list of the only meaningful values
binds like an explicit "undefined".

| Code | Condition (PTX ISA) |
| --- | --- |
| `sparse_metadata_invalid` | A `tcgen05.mma.sp` metadata field outside `0b0100`, `0b1000`, `0b1001`, `0b1100`, `0b1101`, `0b0110`, `0b1110`: 9.7.18.10.9.2 "The only meaningful values of the index are" (`isa_wording` `only_meaningful`); 9.7.18.10.9.3 (`.kind::mxf4`, `.kind::mxf4nvf4`) "Rest of the values result in undefined behavior" (`undefined`) |
| `cp_async_source_size` | `cp.async` with a known `src-size` larger than `cp-size` (cp.async) |
| `invalid_bulk_transfer_size` | `cp.async.bulk` `size` not a multiple of 16 (9.7.10.28.4.1) |
| `bulk_reduction_size` | `cp.reduce.async.bulk` `size` not a multiple of 16 (9.7.10.28.4.2) |
| `bulk_copy_alignment` | `cp.async.bulk` shared `srcMem`/`dstMem` not 16-byte aligned under some legal placement of its object (9.7.10.28.4.1 "must be aligned to 16 bytes"; placement per 5.4.5: a multiple of `.align` or the base-type size unless the input fixes the base); global addresses are not decided |
| `bulk_reduction_alignment` | The same for a `cp.reduce.async.bulk` shared address (9.7.10.28.4.2); a global address with unknown base alignment is `bulk_reduction_base_alignment_unknown` (unsupported) |
| `tmem_address_not_uniform` | `tcgen05.ld`/`tcgen05.st` lanes with different `taddr` (9.7.18.8.3, 9.7.18.8.4) |
| `tmem_aligned_lanes_missing` | `tcgen05.ld`/`tcgen05.st` not executed by every thread of its warp (9.7.18.8.3, 9.7.18.8.4: `.aligned` and the exited-thread clause) |
| `tmem_lifetime_lanes_missing` | `tcgen05.alloc`, `dealloc` or `relinquish_alloc_permit` not executed by every thread of its warp (9.7.18.7.1) |
| `tmem_invalid_alloc_size` | `tcgen05.alloc` nCols outside Table 58 (non-exclusive: a power of two in [32, 512]; exclusive: a multiple of 32 in [32, 512], [32, 576] on sm_107) (9.7.18.7.1) |
| `tmem_nonuniform_alloc_size`, `tmem_nonuniform_dealloc_size` | Lanes use different nCols (9.7.18.7.1) |
| `tmem_increasing_alloc_size` | A later, ordered allocation of the CTA has more columns (9.7.18.7.1) |
| `tmem_alloc_destination_outside_shared_window` | A generic-addressed `tcgen05.alloc` `dst` that points into a global or parameter object in every lane (9.7.18.7.1) |
| `tmem_alloc_after_relinquish` | `tcgen05.alloc` ordered after its CTA's `relinquish_alloc_permit` (9.7.18.7.1 "illegal", read strictly) |
| `tcgen05_cta_group_mixed` | Both `.cta_group::1` and `.cta_group::2` in the kernel (9.7.18.7.1 "must specify the same value"); a static scan of every tcgen05 instruction of the entry, executed or not |
| `aligned_lanes_missing` | Another `.aligned` instruction (tcgen05.wait, barrier.cluster, tensormap.cp_fenceproxy, ldmatrix, stmatrix, tcgen05 lifetime operations) not executed by every thread of the warp ("all threads in the warp must execute the same" instruction) |
| `tmem_lane_alignment_mismatch` | A layout C or F `tcgen05.mma` whose A, D and metadata lane alignments differ ("must use the same Tensor Memory lane alignment") |
| `division_by_zero_address` | An address or TMA coordinate with no known value that depends on an integer `div`/`rem` by 0 (`div`, `rem`: "Division by zero yields an unspecified, machine-specific value"); a result used only as data is not reported |
| `mma_sparsity_version` | `.kind::mxf4`/`.kind::mxf4nvf4` descriptor bit 12 wrong for the target: v0 on sm_100a, sm_103a, sm_110a; v1 on sm_107a (9.7.18.4.2.1, 9.7.18.10.9.3) |
| `tensor_map_uninitialized_bytes` | A program-built tensor map used with some of its 128 bytes unwritten (published with `tensormap.cp_fenceproxy`, or patched with `tensormap.replace ... .global` and used by a TMA); the encoding is undocumented, so the map is not defined. Parameter maps, full copies and [device-built templates](input-json.md#device-built-tensor-maps) are not affected |
| `pointer_out_of_bounds` | Not a PTX rule: an access through a pointer with a declared extent ([pointer extents](input-json.md#pointer-extents)) whose exact byte range is outside `[0, extent)`. An address range not shown inside stays `unsupported` |

`details` locate the instruction instance (PTX line, warp, occurrence) and give
the witness values and, where applicable, `isa_section` and `isa_wording`. For
`sparse_metadata_invalid` they also give the value's `source` (`input_object`,
`constant` or `unwritten_tensor_memory`), the declared values, the field's
position in the metadata operand, `witness_value`, `witness_bits` and
`defined_values`. The witness is a value the input contract permits, not an
observed hardware failure.

## Race witnesses

Each entry of `evidence.races` is one pair of conflicting accesses without a
proved order. `first` and `second` give each access's PTX `location`, `mode`
(`read` or `write`), `bytes`, an `atomic_scope` for atomics, and internal ids.
`overlap` states why the accesses meet; `region` gives the overlapping bytes
when they form a constant range. The search stops at the first race, so
`race_count` is not the number of racing pairs in the kernel. A race with
diagnostic `same_value_writes_unproven` or `same_value_writes_unchecked` is a
pair of unordered writes of the same bytes whose values were not proved equal.

Clusters (or CTAs, without clusters) that behave alike may be analyzed once for
all of them. A race between two such units carries `cross_unit`, the units
(`first_unit`, `second_unit`) and CTAs (`first_cta`, `second_cta`) involved, the
global `allocation` where the accesses meet, and each access's byte shift
relative to the analyzed unit (`first_delta`, `second_delta`).

## Repeated entries

A warning or diagnostic that repeats identically in several units (clusters, or
CTAs without clusters, numbered in launch order) is grouped. A grouped entry
shows the occurrence in the lowest unit and carries `multiplicity` and
`members` (the units as `[first, last]` runs); for diagnostics both are in
`details`. The first entry of a list stands alone, and its other occurrences
follow as the next entry, which counts only them; later grouped entries count
every occurrence, the one shown included. An entry that occurs once has neither
field. Totals such as `warning_count` count every occurrence.

## Resource limits

The CLI accepts `--timeout` and `--memory-limit-mib`; Python accepts
`timeout_seconds` and `memory_limit_mib`. Explicit memory limits are positive
integer MiB values; operating-system limits still apply. `--fail-on` does not
change the result object; it only selects when a finding or other requested
category becomes exit status 1. See
[invocation options](../README.md#verify-a-kernel).

Without a memory limit, a default budget of 90% of the memory the process may
use (physical memory, bounded on Linux by the cgroup limit) is enforced. A run
that reaches it ends with `memory_budget_exceeded`, its `resource` names origin
`default_budget` and the effective `limit`, and `rss_limit_mib` stays null. The
default differs between machines and does not count other processes. The native
option `--default-budget-jobs N` (not combined with `--rss-limit-mib`) enforces
one Nth of the default on each of N concurrent verifiers.
