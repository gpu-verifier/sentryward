#pragma once

#include <vector>

#include "sentryward/algorithm/analysis/phase_database.h"
#include "sentryward/algorithm/analysis/happens_before_graph.h"
#include "sentryward/algorithm/analysis/reachability.h"
#include "sentryward/support/result.h"

namespace sentryward::algorithm {

struct LifecycleHandoffCertificate final {
  PhaseKey phase;
  EventId positive_arrival;
  EventId previous_phase_wait_done;

  friend bool operator==(const LifecycleHandoffCertificate&,
                         const LifecycleHandoffCertificate&) = default;
};

struct LifecycleCertificate final {
  std::vector<LifecycleHandoffCertificate> handoffs;

  friend bool operator==(const LifecycleCertificate&,
                         const LifecycleCertificate&) = default;
};

struct LifecycleWitness final {
  PhaseKey phase;
  EventId positive_arrival;
  PhaseKey previous_phase;
  std::vector<EventId> candidate_waits;

  friend bool operator==(const LifecycleWitness&,
                         const LifecycleWitness&) = default;
};

enum class LifecycleCheckErrorCode {
  kMissingPreviousPhase,
  kPreviousPhaseIncomplete,
  kInvalidPositiveArrival,
  kMissingSuccessfulWaitHandoff,
};

// The name of `code` in the JSON report.
[[nodiscard]] inline const char* ToString(LifecycleCheckErrorCode code) {
  switch (code) {
    case LifecycleCheckErrorCode::kMissingPreviousPhase:
      return "missing_previous_phase";
    case LifecycleCheckErrorCode::kPreviousPhaseIncomplete:
      return "previous_phase_incomplete";
    case LifecycleCheckErrorCode::kInvalidPositiveArrival:
      return "invalid_positive_arrival";
    case LifecycleCheckErrorCode::kMissingSuccessfulWaitHandoff:
      return "missing_successful_wait_handoff";
  }
  return "unknown";
}

struct LifecycleCheckError final {
  LifecycleCheckErrorCode code =
      LifecycleCheckErrorCode::kMissingSuccessfulWaitHandoff;
  LifecycleWitness witness;
};

class LifecycleChecker final {
 public:
  [[nodiscard]] Result<LifecycleCertificate, LifecycleCheckError> check(
      const PhaseDatabase& phases, const HappensBeforeGraph& proof,
      ReachabilityOracle& reachability) const;
};

}  // namespace sentryward::algorithm
