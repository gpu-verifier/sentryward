#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "sentryward/algorithm/analysis/phase_database.h"
#include "sentryward/algorithm/analysis/happens_before_graph.h"
#include "sentryward/algorithm/analysis/reachability.h"
#include "sentryward/algorithm/analysis/wait_reachability_batch.h"
#include "sentryward/support/result.h"
#include "sentryward/algorithm/event_ir/program.h"
#include "sentryward/algorithm/semantics/reference_trace.h"

namespace sentryward::algorithm {

struct LowerFreshnessCertificate final {
  PhaseKey previous_phase;
  std::vector<EventId> effects;
  EventId completion;

  friend bool operator==(const LowerFreshnessCertificate&,
                         const LowerFreshnessCertificate&) = default;
};

// The issue happens before the completion node of next_phase. That node's only
// incoming edges are the certified edges from the phase's effects, so this is
// equivalent to the issue happening before some effect of next_phase.
struct UpperFreshnessCertificate final {
  PhaseKey next_phase;
  EventId reachable_completion;

  friend bool operator==(const UpperFreshnessCertificate&,
                         const UpperFreshnessCertificate&) = default;
};

struct StateWaitCertificate final {
  StateId state;
  EventId definition;

  friend bool operator==(const StateWaitCertificate&,
                         const StateWaitCertificate&) = default;
};

struct ParityWaitCertificate final {
  std::uint8_t parity = 0;

  friend bool operator==(const ParityWaitCertificate&,
                         const ParityWaitCertificate&) = default;
};

struct NamedWaitCertificate final {
  friend bool operator==(const NamedWaitCertificate&, const NamedWaitCertificate&) = default;
};
using WaitKindCertificate =
    std::variant<StateWaitCertificate, ParityWaitCertificate, NamedWaitCertificate>;

struct WaitCertificate final {
  EventId issue;
  EventId done;
  // Initial readiness has no numbered target or completion event.
  std::optional<PhaseKey> target;
  std::optional<EventId> initialization;
  std::optional<EventId> target_completion;
  std::optional<LowerFreshnessCertificate> lower_freshness;
  std::optional<UpperFreshnessCertificate> upper_freshness;
  WaitKindCertificate kind;

  friend bool operator==(const WaitCertificate&, const WaitCertificate&) =
      default;
};

struct WaitEventWitness final {
  EventId issue;
  std::optional<EventId> related_event;
  std::optional<PhaseKey> phase;

  friend bool operator==(const WaitEventWitness&,
                         const WaitEventWitness&) = default;
};

struct WaitReachabilityWitness final {
  EventId issue;
  PhaseKey phase;
  std::vector<EventId> required_events;

  friend bool operator==(const WaitReachabilityWitness&,
                         const WaitReachabilityWitness&) = default;
};

struct WaitStateWitness final {
  EventId issue;
  StateId state;
  PhaseKey target;
  std::optional<EventId> definition;
  std::optional<StateToken> token;

  friend bool operator==(const WaitStateWitness&,
                         const WaitStateWitness&) = default;
};

struct WaitParityWitness final {
  EventId issue;
  PhaseKey target;
  std::uint8_t actual = 0;
  std::uint8_t expected = 0;

  friend bool operator==(const WaitParityWitness&,
                         const WaitParityWitness&) = default;
};

using WaitCheckWitness =
    std::variant<WaitEventWitness, WaitReachabilityWitness, WaitStateWitness,
                 WaitParityWitness, HappensBeforeGraphMutationError>;

enum class WaitCheckErrorCode {
  kUnknownEvent,
  kNotWaitIssue,
  kMissingWaitTarget,
  kMissingWaitOrigin,
  kMissingWaitMilestones,
  kMismatchedWaitDone,
  kMissingInitialization,
  kInitializationNotOrdered,
  kUnknownTargetPhase,
  kTargetPhaseIncomplete,
  kMissingTargetCompletion,
  kTargetCompletionNotOrderedBeforeDone,
  kIssueNotOrderedBeforeDone,
  kMissingPreviousPhase,
  kPreviousPhaseNotOrderedBeforeIssue,
  kMissingPreviousPhaseCompletion,
  kPhaseNumberOverflow,
  kMissingNextPhase,
  kIssueNotOrderedBeforeNextPhase,
  kMissingNextPhaseCompletion,
  kMissingStateDefinition,
  kInvalidStateDefinition,
  kStateBarrierMismatch,
  kMissingStateToken,
  kStatePhaseMismatch,
  kStateDefinitionNotOrderedBeforeIssue,
  kParityMismatch,
  kHappensBeforeGraphMutationFailed,
};

// The name of `code` in the JSON report.
[[nodiscard]] inline const char* ToString(WaitCheckErrorCode code) {
  switch (code) {
    case WaitCheckErrorCode::kUnknownEvent:
      return "unknown_event";
    case WaitCheckErrorCode::kNotWaitIssue:
      return "not_wait_issue";
    case WaitCheckErrorCode::kMissingWaitTarget:
      return "missing_wait_target";
    case WaitCheckErrorCode::kMissingWaitOrigin:
      return "missing_wait_origin";
    case WaitCheckErrorCode::kMissingWaitMilestones:
      return "missing_wait_milestones";
    case WaitCheckErrorCode::kMismatchedWaitDone:
      return "mismatched_wait_done";
    case WaitCheckErrorCode::kMissingInitialization:
      return "missing_initialization";
    case WaitCheckErrorCode::kInitializationNotOrdered:
      return "initialization_not_ordered";
    case WaitCheckErrorCode::kUnknownTargetPhase:
      return "unknown_target_phase";
    case WaitCheckErrorCode::kTargetPhaseIncomplete:
      return "target_phase_incomplete";
    case WaitCheckErrorCode::kMissingTargetCompletion:
      return "missing_target_completion";
    case WaitCheckErrorCode::kTargetCompletionNotOrderedBeforeDone:
      return "target_completion_not_ordered_before_done";
    case WaitCheckErrorCode::kIssueNotOrderedBeforeDone:
      return "issue_not_ordered_before_done";
    case WaitCheckErrorCode::kMissingPreviousPhase:
      return "missing_previous_phase";
    case WaitCheckErrorCode::kPreviousPhaseNotOrderedBeforeIssue:
      return "previous_phase_not_ordered_before_issue";
    case WaitCheckErrorCode::kMissingPreviousPhaseCompletion:
      return "missing_previous_phase_completion";
    case WaitCheckErrorCode::kPhaseNumberOverflow:
      return "phase_number_overflow";
    case WaitCheckErrorCode::kMissingNextPhase:
      return "missing_next_phase";
    case WaitCheckErrorCode::kIssueNotOrderedBeforeNextPhase:
      return "issue_not_ordered_before_next_phase";
    case WaitCheckErrorCode::kMissingNextPhaseCompletion:
      return "missing_next_phase_completion";
    case WaitCheckErrorCode::kMissingStateDefinition:
      return "missing_state_definition";
    case WaitCheckErrorCode::kInvalidStateDefinition:
      return "invalid_state_definition";
    case WaitCheckErrorCode::kStateBarrierMismatch:
      return "state_barrier_mismatch";
    case WaitCheckErrorCode::kMissingStateToken:
      return "missing_state_token";
    case WaitCheckErrorCode::kStatePhaseMismatch:
      return "state_phase_mismatch";
    case WaitCheckErrorCode::kStateDefinitionNotOrderedBeforeIssue:
      return "state_definition_not_ordered_before_issue";
    case WaitCheckErrorCode::kParityMismatch:
      return "parity_mismatch";
    case WaitCheckErrorCode::kHappensBeforeGraphMutationFailed:
      return "happens_before_graph_mutation_failed";
  }
  return "unknown";
}

struct WaitCheckError final {
  WaitCheckErrorCode code = WaitCheckErrorCode::kUnknownEvent;
  WaitCheckWitness witness;
};

class ParallelReachability;

class WaitChecker final {
 public:
  [[nodiscard]] Result<WaitCertificate, WaitCheckError> check(
      EventId issue, const LoweredProgram& program,
      const ReferenceTrace& trace, const PhaseDatabase& phases,
      HappensBeforeGraphBuilder& proof, ReachabilityOracle& reachability) const;

  [[nodiscard]] Result<std::vector<WaitCertificate>, WaitCheckError> checkAll(
      const LoweredProgram& program, const ReferenceTrace& trace,
      const PhaseDatabase& phases, HappensBeforeGraphBuilder& proof,
      ReachabilityOracle& reachability,
      ParallelReachability* parallel = nullptr,
      WaitReachabilityBatchOptions batch_options = {}) const;
};

}  // namespace sentryward::algorithm
