#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sentryward/algorithm/base/shared_optional.h"
#include "sentryward/support/shared_string.h"
#include "sentryward/algorithm/memory/symbolic_address_model.h"
#include "sentryward/algorithm/source_ir/program.h"
#include "sentryward/algorithm/source_ir/ptx_assumptions.h"

namespace sentryward::algorithm {

struct RequiredOrder final {
  SharedString kind;
  MilestoneRef from;
  MilestoneRef to;
  SharedString message;
  // Conjunction of effect endpoints; absent preserves the literal milestone.
  SharedOptional<std::vector<std::uint32_t>> from_effects = std::nullopt;
  // A universal target domain, emitted before taking a source/target product.
  // Absent means the singleton `to`; present storage is immutable and shared
  // across source selections. `to` remains the first endpoint for diagnostics.
  SharedOptional<std::vector<MilestoneRef>> target_domain = std::nullopt;
  [[nodiscard]] std::span<const MilestoneRef> targets() const {
    if (target_domain) return *target_domain;
    return {&to, 1};
  }
};

struct VerificationLimitation final {
  std::string code;
  std::string message;
};

struct SourceViolation final {
  std::string code;
  std::string message;
};

struct SourceArtifact final {
  SourceProgram program;
  std::vector<ConstantAddressBinding> addresses;
  std::vector<RequiredOrder> required_orders;
  std::vector<VerificationLimitation> verification_limitations;
  std::vector<SourceViolation> source_violations;
  PtxAssumptions semantic_assumptions = DefaultPtxAssumptions();
  std::string frontend_assumptions_json = "{}";
  std::string mma_operand_ordering_json = "{}";
  // Address-invariant environment Gamma (JSON array) and per-pair SMT budget
  // (z3 resource units) for the symbolic address model.
  std::string address_invariants_json = "[]";
  // Normalized tensor_properties records (frontend fixed_input.tensor_property_inputs).
  std::string tensor_properties_json = "[]";
  // Class mode's fixed tables whose table atoms the program's lookups name (TableValuation).
  std::string table_atoms_json = "[]";
  SymbolicSolverOptions address_solver;
};

// Throws std::invalid_argument for malformed or unsupported input.
[[nodiscard]] SourceArtifact ReadSourceArtifact(std::string_view text);
[[nodiscard]] SourceArtifact ReadSourceArtifact(std::istream& input);

}  // namespace sentryward::algorithm
