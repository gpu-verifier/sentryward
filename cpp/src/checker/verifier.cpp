#include "sentryward/algorithm/checker/verifier.h"

#include <stdexcept>

namespace sentryward::algorithm {

VerificationStatus VerificationResult::status() const {
  switch (synchronization.status()) {
    case CheckStatus::kRejected:
      return VerificationStatus::kSynchronizationRejected;
    case CheckStatus::kUnsupported:
      return VerificationStatus::kUnsupported;
    case CheckStatus::kInvalidInput:
      return VerificationStatus::kInvalidInput;
    case CheckStatus::kPassed:
      break;
  }
  if (memory_error) {
    return VerificationStatus::kInvalidInput;
  }
  if (!memory) {
    throw std::logic_error("successful synchronization lacks a memory result");
  }
  switch (memory->status) {
    case MemoryRaceStatus::kRaceFound:
      return VerificationStatus::kRaceFound;
    case MemoryRaceStatus::kRaceFree:
      return VerificationStatus::kRaceFree;
    case MemoryRaceStatus::kUnresolved:
      return VerificationStatus::kUnresolved;
  }
  throw std::logic_error("invalid memory race status");
}

}  // namespace sentryward::algorithm
