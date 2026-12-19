#pragma once

#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "sentryward/algorithm/analysis/reachability.h"
#include "sentryward/algorithm/checker/memory_race_checker.h"
#include "sentryward/algorithm/io/source_json.h"
#include "sentryward/algorithm/source_ir/ptx_assumptions.h"

// The verification pipeline: a source artifact through recovery, lowering, the synchronization
// check, the memory check and the frontend value validations to the JSON report.
namespace sentryward::pipeline {

// The value stage's verdict on the same-value write obligations of a race-free memory check
// (MemoryRaceResult::same_value_write_groups) when it did not prove them all: the diagnostic,
// and the failing write when the value stage compared it. Without it the obligations were not
// decided. The reported race pairs the failing write with its partner
// (MemoryRaceResult::same_value_write_partners).
struct SameValueFailure final {
  std::string code, message;
  std::optional<algorithm::AccessId> write;
};

// Invoked while the checked program and its certificate are still alive.
// The finalized verification report (including warnings) is available before
// the consumer starts numerical work; the string view is valid for this call.
// With same-value obligations it is the report of their failure (they are
// unproven at this point); the consumer returns nullopt when it proves them all.
using VerifiedProgramObserver = std::function<std::optional<SameValueFailure>(
    const algorithm::SourceArtifact&, const algorithm::PassCertificate&, const algorithm::MemoryRaceResult&,
    const algorithm::MemoryAccessRecords&, std::string_view)>;

// Called once, after successful synchronization, before memory analysis.
using MemoryInputProvider = std::function<std::vector<algorithm::ConstantAddressBinding>()>;

// Returns a JSON validation or verification report.
// Native producers transfer ownership directly; no source JSON is materialized.
// `established_verdict`: a race-free verified report that already holds for this program (a
// per-unit re-run keeping its class-mode verdict, run.cpp KeepsVerdict). The program's
// happens-before certificate is still built (synchronization must pass), but lifecycle, the race
// search and the frontend value validations are not repeated: `on_verified` receives a complete
// race-free memory result without findings and the established report, which is returned.
[[nodiscard]] std::string AnalyzeSourceArtifact(algorithm::SourceArtifact input,
                                               bool verify = false,
                                               const algorithm::MemoryRaceOptions& memory = {},
                                               const algorithm::PtxAssumptions& assumptions = {},
                                               algorithm::ReachabilityOptions reachability = {},
                                               std::optional<double> wellsync_timeout_seconds = std::nullopt,
                                               const VerifiedProgramObserver& on_verified = {},
                                               const MemoryInputProvider& memory_input = {},
                                               std::string_view established_verdict = {});
[[nodiscard]] std::string AnalyzeSourceArtifact(std::string_view text,
                                               bool verify = false,
                                               const algorithm::MemoryRaceOptions& memory = {},
                                               const algorithm::PtxAssumptions& assumptions = {},
                                               algorithm::ReachabilityOptions reachability = {},
                                               std::optional<double> wellsync_timeout_seconds = std::nullopt,
                                               const VerifiedProgramObserver& on_verified = {});
[[nodiscard]] std::string AnalyzeSourceArtifact(std::istream& input,
                                               bool verify = false,
                                               const algorithm::MemoryRaceOptions& memory = {},
                                               const algorithm::PtxAssumptions& assumptions = {},
                                               algorithm::ReachabilityOptions reachability = {},
                                               std::optional<double> wellsync_timeout_seconds = std::nullopt,
                                               const VerifiedProgramObserver& on_verified = {});

}  // namespace sentryward::pipeline
