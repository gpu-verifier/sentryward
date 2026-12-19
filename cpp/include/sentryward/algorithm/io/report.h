#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "sentryward/algorithm/base/source_location.h"
#include "sentryward/algorithm/checker/witness.h"
#include "sentryward/algorithm/source_ir/program.h"

// Report rendering: the JSON of source locations and synchronization rejections, and the final
// report text.
namespace sentryward::algorithm {

[[nodiscard]] nlohmann::json LocationJson(const SourceLocation& location);

// Adds the rejection fields of `witness` to `report`, with event lists bounded and the named
// events' source locations read from `source`, the program the synchronization check read.
void WriteRejectionReport(nlohmann::json& report, const RejectionWitness& witness,
                          const RejectionContext* context, const SourceProgram& source);

// Completes `report` (memory_analysis_complete, assumptions, stage) and returns its text.
// `duplicate_tma_store_warning_count`: the memory check's count of duplicate TMA store pairs
// reported as warnings instead of races (MemoryRaceResult::warning_count); absent until the memory
// check has recorded its findings. duplicate_tma_store_benign is triggered when it is positive.
[[nodiscard]] std::string RenderReport(nlohmann::json& report,
                                       std::optional<std::size_t> duplicate_tma_store_warning_count = std::nullopt);

}  // namespace sentryward::algorithm
