#include "sentryward/algorithm/io/report.h"

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <variant>

#include "sentryward/algorithm/analysis/happens_before_graph.h"
#include "sentryward/algorithm/analysis/lifecycle_checker.h"
#include "sentryward/algorithm/analysis/phase_boundary.h"
#include "sentryward/algorithm/analysis/wait_checker.h"
#include "sentryward/algorithm/semantics/simulator.h"
#include "sentryward/algorithm/source_ir/ptx_assumptions.h"

namespace sentryward::algorithm {
namespace {
using Json = nlohmann::json;

template <typename Code, std::size_t N>
const char* CodeName(Code code, const char* const (&names)[N]) {
  const auto index = static_cast<std::size_t>(code);
  return index < N ? names[index] : "unknown";
}

Json PhaseJson(PhaseKey phase) {
  return {{"barrier", phase.barrier.value()}, {"generation", phase.phase}};
}

// Bound witness lists and resolve only the event IDs included in the report. `source`: the program
// the synchronization check read, whose instructions give the source events' locations.
class RejectionReport final {
 public:
  void write(Json& report, const RejectionWitness& witness, const RejectionContext* context,
             const SourceProgram& source) {
    static constexpr const char* names[] = {"reference_deadlock", "semantic_violation",
        "initialization_order", "previous_phase_separation", "phase_boundary",
        "wait_condition", "barrier_lifecycle", "hb_graph_mutation", "hb_cycle", "exit_gate"};
    report["rejection_kind"] = names[witness.index()];
    report["rejection"] = Visit(witness);
    report["message"] = report["rejection"].at("message");
    if (context && context->counterexample) {
      const auto& execution = *context->counterexample;
      Json replay{{"candidate_order", Events(execution.candidate_order)},
          {"replayed_candidate_order", Events(execution.replayed_candidate_order)},
          {"executed_prefix", Events(execution.executable_prefix.executedEvents())},
          {"unexecuted_candidate", Events(execution.unexecuted_candidate)},
          {"candidate_order_preserved", execution.candidate_order_preserved}};
      if (execution.stall) replay["first_unexecuted"] = Event(execution.stall->first_unexecuted);
      if (execution.stop) replay["stop"] = Visit(*execution.stop);
      report["counterexample"] = std::move(replay);
    }
    report["source_event_scope"] = "reported_witness_events";
    report["witness_event_list_limit"] = kEventLimit;
    report["witness_event_lists_truncated"] = truncated_;
    report["provenance_events_total"] = context ? context->provenance.total : 0;
    report["source_events"] = Json::array();
    report["synthetic_events"] = Json::array();
    report["unmapped_witness_events"] = Json::array();
    // The named source events' locations: each instruction's location in the program (instruction
    // ids are unique in a checked program). An id at its own index, the usual case, is one record
    // read; for any other, one pass over the program's instruction ids (ids only) finds its first
    // record. O(named events x log segments), plus O(instructions) id reads only for ids that are
    // not their indexes.
    std::map<InstId, SourceLocation> locations;
    if (context)
      for (const auto event : events_)
        if (const auto instruction = context->provenance.source(event)) locations.emplace(*instruction, SourceLocation{});
    if (!locations.empty()) {
      const auto count = source.instructions.size();
      std::map<InstId, std::size_t> missing;
      for (auto& [id, location] : locations) {
        if (id.value() < count && source.instructions.id(id.value()) == id) location = source.instructions.at(id.value()).location;
        else missing.emplace(id, count);
      }
      if (!missing.empty()) {
        std::size_t found = 0;
        for (std::size_t i = 0; i < count && found < missing.size(); ++i) {
          const auto at = missing.find(source.instructions.id(i));
          if (at == missing.end() || at->second != count) continue;
          at->second = i;
          ++found;
        }
        if (found != missing.size())
          throw std::logic_error("rejection report: a source event's instruction is not in the checked program");
        for (const auto& [id, index] : missing) locations.at(id) = source.instructions.at(index).location;
      }
    }
    for (const auto event : events_) {
      if (!context || !context->provenance.contains(event)) {
        report["unmapped_witness_events"].push_back(event.value());
      } else if (const auto instruction = context->provenance.source(event)) {
        const auto& location = locations.at(*instruction);
        report["source_events"].push_back({{"event", event.value()},
            {"instruction", instruction->value()}, {"file", location.file},
            {"line", location.line}, {"column", location.column}});
      } else {
        const auto synthetic = context->provenance.SyntheticOf(event);
        static constexpr const char* kinds[] = {"collective_completion", "mbarrier_phase_completion", "internal_derived"};
        Json item{{"event", event.value()}, {"kind", CodeName(synthetic.kind, kinds)}};
        if (synthetic.sync_id) item["sync_id"] = synthetic.sync_id->value();
        if (synthetic.phase) item["phase"] = PhaseJson(*synthetic.phase);
        report["synthetic_events"].push_back(std::move(item));
      }
    }
  }

 private:
  static constexpr std::size_t kEventLimit = kWitnessEventListLimit; // as ForEachReportedEvent
  std::set<EventId> events_;
  bool truncated_ = false;

  std::uint32_t Event(EventId event) { events_.insert(event); return event.value(); }
  Json Event(std::optional<EventId> event) { return event ? Json(Event(*event)) : Json(nullptr); }

  template <typename Range>
  Json Events(const Range& events) {
    Json items = Json::array();
    for (const auto event : events) {
      if (items.size() == kEventLimit) break;
      items.push_back(Event(event));
    }
    const bool truncated = items.size() < events.size();
    truncated_ |= truncated;
    return {{"events", std::move(items)}, {"total", events.size()}, {"truncated", truncated}};
  }

  template <typename... Types>
  Json Visit(const std::variant<Types...>& value) {
    return std::visit([&](const auto& item) { return Detail(item); }, value);
  }

  Json Detail(const ReferenceDeadlock& value) {
    return {{"message", "The reference execution cannot advance; events remain blocked."},
        {"executed", Events(value.executed)}, {"blocked", Events(value.blocked)}};
  }
  Json Detail(const SemanticViolation& value) {
    Json result{{"code", ToString(value.code)}, {"message", value.message}, {"event", Event(value.event)}};
    if (value.barrier) result["barrier"] = value.barrier->value();
    if (value.sync_id) result["sync_id"] = value.sync_id->value();
    if (value.state) result["state"] = value.state->value();
    return result;
  }
  Json Detail(const InitializationOrderWitness& value) {
    return {{"message", "A barrier effect is not ordered after its initialization."},
        {"phase", PhaseJson(value.phase)}, {"effect", Event(value.effect)},
        {"initialization", Event(value.initialization)}, {"counterexample_schedule", Events(value.counterexample_schedule)}};
  }
  Json Detail(const PreviousPhaseSeparationWitness& value) {
    return {{"message", "A barrier effect is not ordered after all previous-phase effects."},
        {"phase", PhaseJson(value.phase)}, {"effect", Event(value.effect)},
        {"previous_phase", PhaseJson(value.previous_phase)},
        {"unordered_previous_effects", Events(value.unordered_previous_effects)},
        {"counterexample_schedule", Events(value.counterexample_schedule)}};
  }
  Json Detail(const PhaseBoundaryError& value) {
    Json result = Visit(value.witness);
    result["code"] = ToString(value.code);
    result["message"] = std::string("Phase boundary check failed: ") + ToString(value.code) + ".";
    return result;
  }
  Json Detail(const std::monostate&) { return Json::object(); }
  Json Detail(const PhaseBalanceWitness& value) {
    return {{"phase", PhaseJson(value.phase)}, {"expected_arrivals", value.expected_arrivals},
        {"actual_arrivals", value.actual_arrivals}, {"transaction_total", value.transaction_total},
        {"arrival_increment_total", value.arrival_increment_total}};
  }
  Json Detail(const PhaseIdealWitness& value) {
    Json vertices = Json::array();
    for (auto i = value.ideal.find_first(); i != DynamicBitset::npos && vertices.size() < kEventLimit;
         i = value.ideal.find_next(i)) vertices.push_back(i);
    const auto total = value.ideal.count();
    const bool truncated = vertices.size() < total;
    truncated_ |= truncated;
    return {{"phase", PhaseJson(value.phase)}, {"arrival_total", value.arrival_total},
        {"transaction_total", value.transaction_total}, {"arrival_increment_total", value.arrival_increment_total},
        {"omitted_effect", Event(value.omitted_effect)},
        {"ideal", {{"local_vertices", std::move(vertices)}, {"total", total}, {"truncated", truncated}}},
        {"topological_schedule", Events(value.topological_schedule)}};
  }
  Json Detail(const PhaseSolverWitness& value) {
    static constexpr const char* names[] = {"ok", "infeasible", "invalid_input", "arithmetic_overflow", "flow_failure"};
    return {{"phase", PhaseJson(value.phase)}, {"solver_status", CodeName(value.status, names)}};
  }
  Json Detail(const WaitCheckError& value) {
    Json result = Visit(value.witness);
    result["code"] = ToString(value.code);
    result["message"] = std::string("Wait check failed: ") + ToString(value.code) + ".";
    return result;
  }
  Json Detail(const WaitEventWitness& value) {
    Json result{{"issue", Event(value.issue)}, {"related_event", Event(value.related_event)}};
    if (value.phase) result["phase"] = PhaseJson(*value.phase);
    return result;
  }
  Json Detail(const WaitReachabilityWitness& value) {
    return {{"issue", Event(value.issue)}, {"phase", PhaseJson(value.phase)}, {"required_events", Events(value.required_events)}};
  }
  Json Detail(const WaitStateWitness& value) {
    Json result{{"issue", Event(value.issue)}, {"state", value.state.value()},
        {"target", PhaseJson(value.target)}, {"definition", Event(value.definition)}};
    if (value.token) result["token"] = PhaseJson({value.token->barrier, value.token->phase});
    return result;
  }
  Json Detail(const WaitParityWitness& value) {
    return {{"issue", Event(value.issue)}, {"target", PhaseJson(value.target)},
        {"actual_parity", value.actual}, {"expected_parity", value.expected}};
  }
  Json Detail(const LifecycleCheckError& value) {
    return {{"code", ToString(value.code)},
        {"message", std::string("Barrier lifecycle check failed: ") + ToString(value.code) + "."},
        {"phase", PhaseJson(value.witness.phase)}, {"positive_arrival", Event(value.witness.positive_arrival)},
        {"previous_phase", PhaseJson(value.witness.previous_phase)},
        {"candidate_waits", Events(value.witness.candidate_waits)}};
  }
  Json Detail(const HappensBeforeGraphMutationError& value) {
    Json result{{"code", ToString(value.code)},
        {"message", std::string("Happens-before graph update failed: ") + ToString(value.code) + "."},
        {"from", Event(value.from)}, {"to", Event(value.to)}};
    if (value.phase) result["phase"] = PhaseJson(*value.phase);
    return result;
  }
  Json Detail(const FinalHappensBeforeCycleWitness& value) {
    return {{"message", "The constructed happens-before graph contains a cycle."},
        {"partial_topological_order", Events(value.partial_topological_order)}};
  }
  Json Detail(const ExitGateWitness& value) {
    return {{"code", "exit_gate_unsatisfiable"},
        {"message", "A thread that never arrives at a CTA-wide barrier phase exits only after the phase "
                    "completes, but the phase waits for that exit."},
        {"phase", PhaseJson(value.phase)}, {"exit", Event(value.exit)}, {"completion", Event(value.completion)}};
  }
};
}  // namespace

Json LocationJson(const SourceLocation& location) {
  return {{"file", location.file}, {"line", location.line}, {"column", location.column}};
}

std::string RenderReport(Json& report, std::optional<std::size_t> duplicate_tma_store_warning_count) {
  const auto status = report.value("status", "");
  report["memory_analysis_complete"] = report.contains("memory_analysis") &&
      (status == "race_free" || status == "potential_race") &&
      report.value("unresolved_count", std::size_t{0}) == 0;
  Json usage = Json::array();
  const auto flags = report.value("semantic_assumptions", Json::object());
  const auto frontend = report.value("frontend_assumptions", Json::object());
  for (const auto& entry : AssumptionPool()) {
    const bool enabled = flags.value(entry.key, false);
    Json triggered = enabled ? Json(nullptr) : Json(false);
    if (enabled && entry.key == "duplicate_tma_store_benign" && duplicate_tma_store_warning_count)
      triggered = *duplicate_tma_store_warning_count > 0;
    if (enabled && entry.key == "representative_election" && frontend.contains("election_uses"))
      triggered = frontend["election_uses"] > 0;
    if (enabled && entry.key == "clc_always_fails" && frontend.contains("clc_uses"))
      triggered = frontend["clc_uses"] > 0;
    if (enabled && entry.key == "representative_branches" && frontend.contains("representative_branch_uses"))
      triggered = frontend["representative_branch_uses"] > 0;
    if (enabled && entry.key == "bounded_computation_loops" && frontend.contains("bounded_loop_uses"))
      triggered = frontend["bounded_loop_uses"] > 0;
    if (enabled && entry.key == "order_independent_atomics" && frontend.contains("atomic_uses"))
      triggered = frontend["atomic_uses"] > 0;
    usage.push_back({{"label", entry.label}, {"key", entry.key}, {"category", "analysis assumption"},
        {"text", entry.text}, {"enabled", enabled}, {"triggered", triggered}});
  }
  report["assumptions"] = std::move(usage);
  report["assumption_reporting"] = "triggered=null means applicability was not measured or analysis was not reached";
  if (!report.contains("stage")) {
    if (status == "not_wellsynced") report["stage"]="synchronization_check";
    else if (status == "potential_race" || status == "memory_analysis_inconclusive") report["stage"]="memory_check";
    else if (status == "invalid_event_view" || status == "event_view_unsupported") report["stage"]="event_view_validation";
    else if (status == "shared_memory_value_unproven") report["stage"]="shared_memory_value_check";
    else if (status == "unsafe_lifecycle") report["stage"]="lifecycle_check";
    else if (status == "internal_error" || status == "allocation_failed") report["stage"]="verification";
  }
  return report.dump();
}

void WriteRejectionReport(Json& report, const RejectionWitness& witness, const RejectionContext* context,
                          const SourceProgram& source) {
  RejectionReport{}.write(report, witness, context, source);
}

}  // namespace sentryward::algorithm
