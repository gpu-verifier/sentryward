#pragma once
// The comparison's options and report, and the hook through which a caller adds premises.
#include "sentryward/reference_guided/document.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rg {
struct Arena;
struct EquivalenceContext;
// A native caller may build Arena-scoped premises before either expression
// is imported. This is not a user-facing configuration format. The receipt is
// included in the report.
using ContextBuilder = std::function<void(Arena &, const J &, EquivalenceContext &, J &)>;
// The kernel's decided branch conditions (scalar_fold::BranchConditions converted):
// a raw document of their own (the kernel side's allocation names, as the kernel document) and one entry
// per dynamic visit of a decided branch in the launch, with the predicate value that takes the decided
// side. `unavailable` (nonempty: the reason) when some visit has no condition. Read only by the
// counterexample probe.
struct ConditionSet {
  struct Entry {
    Edge value{0};
    bool required = false, member = false;
    uint64_t line = 0, thread = 0, visit = 0, decision = 0;
    std::array<uint64_t, 3> cta{};
  };
  Document document;
  std::vector<std::vector<Id>> free;  // the free index levels of each node (as Importer::free)
  std::vector<Entry> entries;
  std::string unavailable;
  J statistics = J::object();
};
struct ComparisonOptions {
  double seconds=100; std::size_t family_limit=0;
  bool ep_profile=false;
  // The documented floating range premise (assumption floating_values_in_range,
  // docs/assumptions.md); without it the importers drop no range bound.
  bool floating_range_premise=true;
  // The right document is a PTX kernel's expression: import it with the hardware value rule
  // (Importer::hardware_value), which reads the PTX instruction images of its nodes.
  bool kernel_hardware_values=false;
  // The affine state pattern's state budget (AffineStateLimits::states, the same default).
  std::uint64_t affine_state_max_states=131072;
  // Proof work bounds (Checker; the defaults are the patterns' own): linear-reduction case analyses
  // (case variables, rebuild nodes), finiteness-chain predicates (count, depth), the factor on the
  // linear-reduction and exponential-polynomial budgets, and the families after which the cases on one
  // output coordinate stop being tried.
  std::size_t case_variable_limit=6, case_rebuild_limit=20000;
  std::size_t chain_predicate_limit=4, chain_predicate_depth=8;
  std::uint64_t budget_scale=1;
  std::size_t max_point_case_declines=8;
  // A memory bound, not a verdict bound: when nonzero, the comparison ends a segment at the
  // first output-family boundary at which the estimated size of its Arena-scoped state
  // (segment_bytes, comparison_memory.hpp: Arena and pattern nodes, match and anchor memos, piece
  // nodes) is at least this many bytes, and the next segment rebuilds all Arena-scoped state
  // from the inputs (compare, comparison.cpp). 0: one Arena for the whole comparison.
  std::size_t segment_bytes=0;
  // Reference reductions one linear-reduction attempt may collect (LinearReductionBudget::targets, the same default).
  std::size_t reduction_targets=4;
  // Comparison rounds (rg::compare, work_bounds.h): the counts above (except segment_bytes and
  // budget_scale) and every route bound of the checker are round 1's; a family left unproved after a
  // route bound was hit is compared again in the next round with every route bound times
  // route_bound_factor (at least 2), until it is proved, a round reaches it with no hit, or the time
  // or memory limit. false: round 1 only (a single round with no escalation; a not-proven may then
  // depend on a route bound, so production escalates). Factor 4: a round recomputes every queued
  // family, and most of a family's cost is its other routes, so the number of rounds dominates the
  // cost; the overshoot is at most 4x the bound a family needs.
  bool escalate_route_bounds=true;
  std::uint64_t route_bound_factor=4;
  // A first route followed by another representation (the copies fallback, run_pipeline.hpp).
  // stop_at_final_not_proven: the comparison ends at its first family that is final not proven
  // (unproved with no route bound hit, or stack-limited), reported as
  // "stopped_at_final_not_proven"; no larger bound proves it, so the comparison cannot become
  // equivalent. later_round_seconds (0: none): rounds after the first end once the comparison has
  // run this long (status timeout, "stopped_at_later_round_share"); round 1 keeps `seconds`.
  // Scheduling only: the reported status is never equivalent unless every family was proved.
  bool stop_at_final_not_proven=false;
  double later_round_seconds=0;
  // Called with the round records so far (the form of route_bound_rounds; the open round last, its
  // "end" "open") when a round closes, on a timeout, and at a family boundary at most every 2 s, so
  // a caller can keep them past a whole-run limit (run_pipeline.hpp: the monitor checkpoint).
  std::function<void(const J &)> on_rounds;
  // The counterexample probe (counterexample_probe.hpp): when the two sides are certified different at a
  // valid input, the comparison stops with status not_equivalent and the witness. `counterexample_scope`:
  // the input's branch decisions, reported with a witness (the analysis scope of the kernel expression).
  bool counterexample_probe=true;
  J counterexample_scope=J::object();
  // Nonempty (the reason): the kernel expression holds only under branch decisions whose conditions the probe
  // cannot evaluate; certified differences are then recorded as unconfirmed candidates, never a result.
  std::string counterexample_scope_unchecked;
  // The probe's fixed time allowance (seconds) on top of its share of the comparison's time; the pipeline passes
  // a tenth of the run's time before the comparison, between 0.5 s and 5 s, so a short run is not slowed by the
  // full 5 s.
  double counterexample_time_floor=5.0;
  // The kernel's decided branch conditions (null: none were captured). With counterexample_scope_unchecked
  // "user_branch_decisions", a certified difference is a witness only when the probe finds every decided
  // condition certainly on its decided side at the witness input (counterexample_probe.hpp).
  std::shared_ptr<const ConditionSet> branch_conditions;
};
// The comparison report; its "status" field is the outcome.
struct ComparisonResult {
  J report;
  static ComparisonResult from_report(J report) {return {std::move(report)};}
};
} // namespace rg
