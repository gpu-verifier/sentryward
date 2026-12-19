#pragma once

#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "sentryward/support/result.h"
#include "sentryward/algorithm/event_ir/program.h"
#include "sentryward/algorithm/semantics/reference_trace.h"

namespace sentryward::algorithm {

enum class SimulationErrorCode {
  kMalformedProgram,
  kDeadlock,
  kUseBeforeInitialization,
  kDuplicateInitialization,
  kZeroExpectedArrivals,
  kArrivalUnderflow,
  kTransactionOverflow,
  kTransactionUnderflow,
  kPhaseOverflow,
  kMissingSuccessfulWaitHandoff,
  kMissingStateToken,
  kStateBarrierMismatch,
  kStaleStateWait,
  kInvalidParity,
  kStaleParityWait,
  kWaitDoneBeforeIssue,
  kWaitTargetIncomplete,
  kCollectiveMismatch,
  kUnexpectedUrgentEvent,
  kArrivalOverflow,
  kNamedArrivalCountMismatch,
};

// The name of `code` in the JSON report.
[[nodiscard]] inline const char* ToString(SimulationErrorCode code) {
  switch (code) {
    case SimulationErrorCode::kMalformedProgram:
      return "malformed_program";
    case SimulationErrorCode::kDeadlock:
      return "deadlock";
    case SimulationErrorCode::kUseBeforeInitialization:
      return "use_before_initialization";
    case SimulationErrorCode::kDuplicateInitialization:
      return "duplicate_initialization";
    case SimulationErrorCode::kZeroExpectedArrivals:
      return "zero_expected_arrivals";
    case SimulationErrorCode::kArrivalUnderflow:
      return "arrival_underflow";
    case SimulationErrorCode::kTransactionOverflow:
      return "transaction_overflow";
    case SimulationErrorCode::kTransactionUnderflow:
      return "transaction_underflow";
    case SimulationErrorCode::kPhaseOverflow:
      return "phase_overflow";
    case SimulationErrorCode::kMissingSuccessfulWaitHandoff:
      return "missing_successful_wait_handoff";
    case SimulationErrorCode::kMissingStateToken:
      return "missing_state_token";
    case SimulationErrorCode::kStateBarrierMismatch:
      return "state_barrier_mismatch";
    case SimulationErrorCode::kStaleStateWait:
      return "stale_state_wait";
    case SimulationErrorCode::kInvalidParity:
      return "invalid_parity";
    case SimulationErrorCode::kStaleParityWait:
      return "stale_parity_wait";
    case SimulationErrorCode::kWaitDoneBeforeIssue:
      return "wait_done_before_issue";
    case SimulationErrorCode::kWaitTargetIncomplete:
      return "wait_target_incomplete";
    case SimulationErrorCode::kCollectiveMismatch:
      return "collective_mismatch";
    case SimulationErrorCode::kUnexpectedUrgentEvent:
      return "unexpected_urgent_event";
    case SimulationErrorCode::kArrivalOverflow:
      return "arrival_overflow";
    case SimulationErrorCode::kNamedArrivalCountMismatch:
      return "named_barrier_count_mismatch";
  }
  return "unknown";
}

struct ReferenceDeadlock final {
  std::vector<EventId> executed;
  std::vector<EventId> blocked;
};

struct SemanticViolation final {
  SimulationErrorCode code;
  std::optional<EventId> event;
  std::optional<BarrierLifetimeId> barrier;
  std::optional<SyncId> sync_id;
  std::optional<StateId> state;
  std::string message;
};

using SimulationWitness = std::variant<ReferenceDeadlock, SemanticViolation>;

struct SimulationError final {
  SimulationErrorCode code;
  SimulationWitness witness;
  ReferenceTrace prefix;
};

struct ReplayResult final {
  struct Stall final {
    EventId first_unexecuted;

    friend bool operator==(const Stall&, const Stall&) = default;
  };

  ReferenceTrace prefix;
  std::vector<EventId> requested_order;
  std::vector<EventId> unexecuted;
  bool requested_order_preserved = true;
  std::optional<Stall> stall;
};

struct SimulationStatistics final {
  std::size_t event_families = 0;
  std::size_t dependency_relations = 0;
  std::size_t template_batches = 0;
  std::size_t template_events = 0;
  std::size_t arrival_batches = 0;
  std::size_t batched_arrivals = 0;
};

struct SimulationOptions final {
  // Strict mode: reject negative transaction counts.
  bool reject_negative_tx = false;
  bool batch_arrivals = true;
  bool batch_templates = true;
  SimulationStatistics* statistics = nullptr;
};

class ReferenceSimulator final {
 public:
  [[nodiscard]] Result<ReferenceTrace, SimulationError> Run(
      const LoweredProgram& program,
      const SimulationOptions& options = {}) const;

  [[nodiscard]] Result<ReplayResult, SimulationError> ReplayPrefix(
      const LoweredProgram& program, std::span<const EventId> requested_order,
      const SimulationOptions& options = {}) const;
  [[nodiscard]] Result<ReplayResult, SimulationError> ReplayPrefix(
      const LoweredProgram& program, const TraceEventIds& requested_order,
      const SimulationOptions& options = {}) const {
    const std::vector<EventId> concrete(requested_order.begin(), requested_order.end());
    return ReplayPrefix(program, std::span<const EventId>(concrete), options);
  }
};

}  // namespace sentryward::algorithm
