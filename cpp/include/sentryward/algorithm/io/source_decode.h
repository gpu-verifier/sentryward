#pragma once

#include <iosfwd>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "sentryward/algorithm/io/source_json.h"

// The steps of ReadSourceArtifact, for a driver that inspects the parsed envelope before decoding.
namespace sentryward::algorithm {

// A structurally invalid source artifact (the report's invalid_event_view_structure).
struct SourceIrError : std::invalid_argument { using std::invalid_argument::invalid_argument; };

// The parsed envelope (`root`, without the streamed records) and the records decoded while parsing.
struct ParsedSourceArtifact {
  nlohmann::json root;
  SourceArtifact records;
  std::string record_error;
  bool cached_records = false;
};

// Strict JSON parse; throws SourceIrError for invalid JSON.
[[nodiscard]] ParsedSourceArtifact ParseSourceArtifact(std::string_view text);
[[nodiscard]] ParsedSourceArtifact ParseSourceArtifact(std::istream& input);
// The checked artifact; throws SourceIrError (or nlohmann::json exceptions) when it is malformed.
[[nodiscard]] SourceArtifact DecodeSourceArtifact(ParsedSourceArtifact parsed);
// Checks the effect groups of the required orders against their async operations and, with
// `check_memory`, the memory bindings of empty groups; throws SourceIrError.
void ValidateRequiredEffectGroups(const SourceArtifact& source, bool check_memory = true);

}  // namespace sentryward::algorithm
