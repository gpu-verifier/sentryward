#pragma once
#include <chrono>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include "sentryward/scalar_fold/artifact.h"
#include "sentryward/scalar_fold/graph.h"
#include "sentryward/scalar_fold/output_family.h"
#include "sentryward/value_analysis/memory_elimination.h"
#include "sentryward/value_analysis/unit_lifting.h"

namespace sentryward::value_analysis {
struct ScalarFoldOptions {
  bool compact_output_families = false;
  std::size_t max_nodes = 2000000;
  // Class mode: a class whose units fill a member box is lifted as member families (one body
  // per output over the member coordinates) by default. True selects the copies-first order, for
  // diagnosis: per-member copies while they fit the node budget, member families otherwise.
  bool copies_first = false;
  // No node budget stop (terminal bounds are lifted, work_bounds): max_nodes still paces the collections and
  // decides the representation (member copies vs families, the copies/families retries, cache
  // retention), but a graph over it never ends the lowering; above it the frontier collections are
  // paced by a ceiling that doubles whenever a collection leaves the graph at or above it.
  bool unbounded_nodes = false;
  // Projection-cache retention size, in graph nodes (0: the pressure point only). While the graph is
  // below max(pressure point, this), a frontier collection keeps every cached projection and a
  // completed-output collection (which still runs at the pressure point) keeps the cached
  // projections as roots; at or above it they evict the cached projections no output and no pending
  // request reaches. It decides only which cached projections survive a collection: max_nodes still
  // paces the collections and chooses the representations, and a collection never changes a value.
  // The analysis sets it from the memory limit (run_scalar_analysis.hpp).
  std::size_t retained_projection_nodes = 0;
  // Projection uses an explicit worklist; this bounds nested Fold binders.
  std::size_t max_recursion = 2048;
  std::size_t max_outputs = 1000000;
  std::size_t collection_interval = 128; // Completed outputs between live-root collections; zero disables.
  std::size_t max_pending_projections = 2000000;
  // Default: use a quarter of the graph budget as the allocation quantum.
  // Small live graphs must not trigger repeated eviction of reusable
  // projections every few thousand temporary nodes. Explicit small values
  // remain useful for moving-GC stress tests; zero disables construction GC.
  std::size_t construction_collection_interval = std::numeric_limits<std::size_t>::max();
  // Cross-CTA value lifting mode (unit_lifting.h): BlockIndex stays a unit
  // parameter and every body is instantiated for its unit before the output
  // tail. Null: no lifting (BlockIndex values are literals).
  const UnitLifting* unit_lifting = nullptr;
  // Equivalence runs: per allocation, the bytes the binding compares. Stores
  // into such an allocation are projected only at those bytes. Allocations
  // without an entry, and lifting mode (representative regions), project
  // every stored byte. Null: no binding.
  const std::map<std::string, scalar_fold::ComparedOutput>* compared_outputs = nullptr;
  // A wall-clock bound (lowerBranchConditions only): past it the lowering fails (scalar_fold_time_limit).
  // Unset for every other lowering.
  std::optional<std::chrono::steady_clock::time_point> deadline;
};
struct ScalarFoldOutput {
  ConstantRegion region;
  scalar_fold::Ref value;
};
// A reachable undefined behavior (docs/output-json.md, result undefined_behavior): the ISA
// condition an instruction instance violates, where the offending value comes from and a
// value the input contract allows there that violates it.
struct UndefinedBehaviorWitness {
  std::string condition, isa_reference;
  std::string isa_section;       // the PTX ISA section that states the condition
  std::string isa_wording;       // "undefined": it names the rest undefined; "only_meaningful": it lists the only meaningful values
  std::string source;            // "input_object", "constant" or "unwritten_tensor_memory"
  std::string object;            // input_object: the object
  std::string property;          // input_object: "field_values", or "none" (every value)
  std::uint64_t operand_byte = 0; // byte of the operand value (its documented layout)
  unsigned field = 0;            // 4-bit field within that byte: 0 low, 1 high
  std::uint64_t value = 0;       // the witness field value
  std::optional<std::uint64_t> object_byte_offset;
  std::vector<std::uint64_t> declared_values, defined_values;
};
struct ScalarFoldDiagnostic {
  std::string code, message;
  std::optional<MemoryInstance> operation;
  std::optional<UndefinedBehaviorWitness> undefined_behavior = std::nullopt;
};
// The phases of the scalar-fold lowering, in order (ScalarFoldResult::FailureSite).
enum class ScalarFoldPhase : char {
  None = 0,
  Prerequisites = 'a',
  NormalizedReads = 'b',
  Budgets = 'c',
  OutputFamilies = 'd',
  // Items in record order: a normalized output group, a contiguous scalar run or one record.
  OutputRecords = 'e',
  // Final instantiation and consolidation.
  Instantiation = 'f',
};
struct ScalarFoldResult {
  scalar_fold::Graph graph;
  std::vector<ScalarFoldOutput> outputs;
  std::vector<scalar_fold::OutputFamily> output_families;
  bool complete = false;
  std::optional<ScalarFoldDiagnostic> diagnostic;
  std::size_t source_outputs = 0;
  std::size_t nodes_before_final_collection = 0;
  std::size_t nodes_reclaimed = 0;
  std::size_t construction_collections = 0;
  // Work counters of the reduction-domain splits: projections that a read crossing the current
  // Fold piece abandoned and retried on the refined pieces (RetryFoldDomain), and cuts that a
  // fold-domain plan placed before any projection (zero unless a plan runs).
  std::size_t fold_domain_retries = 0;
  std::size_t planned_fold_cuts = 0;
  std::size_t peak_construction_nodes = 0;
  std::size_t shared_view_projection_hits = 0;
  // Native operand fragments (matchSlices) whose view was an earlier equal fragment's (IndexedSourceMatcher).
  std::size_t native_fragment_reuses = 0;
  // Matcher proofs of one native fragment reused by a later fragment of the same size.
  std::size_t native_fragment_proof_reuses = 0;
  // Byte slices of an integer narrowing or constant byte shift taken from the source directly.
  std::size_t narrowing_slice_projections = 0;
  std::size_t output_families_merged = 0;
  // Class mode: collections under node pressure that merged pending (not yet lifted) outputs
  // among themselves. Zero for every lowering that never stays at the pressure point.
  std::size_t pending_output_merges = 0;
  std::size_t spatial_families_projected = 0;
  std::size_t spatial_outputs_projected = 0;
  // Output cells built from symbolic stores over constant cells (scatteredOutput).
  std::size_t scattered_outputs = 0;
  std::size_t spatial_template_operations = 0;
  // Lifting mode only (ScalarFoldOptions::unit_lifting).
  struct Lifting {
    std::size_t parameters = 0; // unit coordinate leaves emitted
    std::size_t declined = 0;   // BlockIndex reads answered "unknown"
    // Positioned reads over a table-valued δ (UnitLifting::valued_shifted) read at their exact cell.
    std::size_t shifted_positions = 0;
    // Set when lifting cannot finish exactly: the driver restarts per unit.
    bool refused = false;
    // Classes lifted as member families (some output of theirs became member families).
    std::size_t member_family_classes = 0;
    // Lifted reduced outputs merged into another class's output of the same element family
    // (mergeReducedClasses): one per class beyond the first of each merged group.
    std::size_t merged_reduced_classes = 0;
    // Member families first (copies_first false): the copies-first order would have copied at
    // least one class lifted as member families (its copies fit the node budget). The driver's
    // comparison fallback redoes the lowering copies-first only then.
    bool copies_fit = false;
    // Copies first: classes with a member box that were copied.
    std::size_t copied_box_classes = 0;
    // Member families first: classes lifted as member families on a strided (mixed-radix) member box
    // only, i.e. classes whose copies do not fit and that have no contiguous box (copied before strided
    // boxes). The driver's comparison fallback redoes such a lowering copies-first, without strided
    // boxes, when the member-family comparison ends not proven.
    std::size_t strided_box_classes = 0;
    // Copies first: classes copied that member families first lifts on a strided box only.
    std::size_t strided_copied_classes = 0;
  } lifting;
  // Where the lowering stopped when `diagnostic` is set (for class mode's
  // first-item rule, run_lifting.hpp).
  struct FailureSite {
    ScalarFoldPhase phase = ScalarFoldPhase::None;
    std::size_t items = 0;             // OutputRecords items started, the failing one included
    std::optional<std::size_t> record; // the last started item's first record (index of memory.outputs)
    bool output_families = false;      // memory.output_families was non-empty
    std::size_t completed_outputs = 0; // outputs completed when it failed
    bool literal_message = false;      // the message is a literal at its fail() site
  } failure_site;
};
// Pure, ideal-arithmetic projection after checked memory elimination.
// Preserves allocation identities and ordered numerical conversion attributes.
ScalarFoldResult lowerScalarFold(
    const value_ir::Graph&, const MemoryEliminationResult&,
    const ScalarFoldOptions& options = {});
// One observed visit of a decided conditional branch (frontend branch-scope capture): the predicate
// register's value at the branch, the thread group that reached it (every thread of the group made this
// visit), the visit's provenance and the predicate value that takes the decided side.
struct BranchConditionRequest {
  value_ir::Value predicate;
  value_ir::ThreadGroupId group{};
  std::uint64_t line = 0, visit = 0, decision = 0;
  bool required = false;
};
// The decided branch conditions of `requests` (scalar_fold::BranchConditions), projected after a
// complete lowering with the same value graph, memory elimination and options (lifting included): every
// thread of every request's group, and in class mode every member of its representative's class. A
// separate lowering with its own graph: the outputs' lowering is not touched, and the lifting site
// counters are restored, so its course and results are those of a run without conditions. Any failure
// leaves the set `unavailable`. Cost: O(instances x condition cone) nodes, at most `max_instances`
// instances, `max_nodes` nodes and `seconds` of wall clock (else unavailable).
scalar_fold::BranchConditions lowerBranchConditions(
    const value_ir::Graph&, const MemoryEliminationResult&, const ScalarFoldOptions&,
    const std::vector<BranchConditionRequest>& requests, std::size_t max_instances, double seconds,
    std::size_t max_nodes);
} // namespace sentryward::value_analysis
