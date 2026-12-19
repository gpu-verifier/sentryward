#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "sentryward/algorithm/memory/constant_address_model.h"

namespace sentryward::algorithm {

// The prefix of a TensorPropertySymbol.
inline constexpr std::string_view kTensorPropertySymbolPrefix = "tensor_property:";
// The internal table-lookup symbol of an input object's elements under tensor_properties:
// an address offset term {"operator":"gather","symbol":S,"args":[element byte offset]}.
inline std::string TensorPropertySymbol(std::string_view object, std::string_view element_type) {
  return std::string(kTensorPropertySymbolPrefix) + std::string(object) + ":" + std::string(element_type);
}
// The object and element type of a TensorPropertySymbol (the element type has no ':'), else nullopt.
inline std::optional<std::pair<std::string, std::string>> ParseTensorPropertySymbol(std::string_view symbol) {
  constexpr auto prefix = kTensorPropertySymbolPrefix;
  if (!symbol.starts_with(prefix)) return std::nullopt;
  const auto split = symbol.rfind(':');
  if (split < prefix.size()) return std::nullopt;
  return std::pair{std::string(symbol.substr(prefix.size(), split - prefix.size())),
                   std::string(symbol.substr(split + 1))};
}
// The symbol of an element function of those elements (a canonical operator tree `function`
// over the element value): {"operator":"gather","symbol":S,"args":[element byte offset],
// "object":O,"lower":L,"upper":U}, an exact deterministic value within [L, U].
inline std::string TensorPropertyFunctionSymbol(std::string_view object, std::string_view element_type,
                                                std::string_view function) {
  return "tensor_property_function:" + std::to_string(object.size()) + ":" + std::string(object) + ":" +
         std::string(element_type) + ":" + std::string(function);
}
// The object, element type and function text of a TensorPropertyFunctionSymbol, else nullopt
// (the object is length-prefixed, the element type has no ':'). O(symbol length).
inline std::optional<std::tuple<std::string, std::string, std::string>> ParseTensorPropertyFunctionSymbol(
    std::string_view symbol) {
  constexpr std::string_view prefix = "tensor_property_function:";
  if (!symbol.starts_with(prefix)) return std::nullopt;
  symbol.remove_prefix(prefix.size());
  const auto colon = symbol.find(':');
  if (colon == std::string_view::npos || colon == 0 || colon > 9) return std::nullopt;
  std::size_t length = 0;
  for (const char digit : symbol.substr(0, colon)) {
    if (digit < '0' || digit > '9') return std::nullopt;
    length = length * 10 + std::size_t(digit - '0');
  }
  symbol.remove_prefix(colon + 1);
  if (symbol.size() < length + 2 || symbol[length] != ':') return std::nullopt;
  const auto object = symbol.substr(0, length);
  symbol.remove_prefix(length + 1);
  const auto split = symbol.find(':');
  if (split == std::string_view::npos || split == 0) return std::nullopt;
  return std::tuple{std::string(object), std::string(symbol.substr(0, split)), std::string(symbol.substr(split + 1))};
}

// The parts of an element function's canonical text (frontend execution_impl.hpp, WithAbstract):
// `op(lin(k,a,F),c)` or `op(c,lin(k,a,F))`, the exact value of op on k + a*F and the constant c,
// where F is the element value `x` or another element-function text of the same element.
// Numbers are decimal integers. Nothing for any other text. O(text length).
struct ElementFunctionText final {
  std::string op, k, a, inner, constant;
  bool constant_right = true;
};
inline std::optional<ElementFunctionText> ParseElementFunction(std::string_view text) {
  const auto integer = [](std::string_view s) {
    if (!s.empty() && s.front() == '-') s.remove_prefix(1);
    return !s.empty() && s.find_first_not_of("0123456789") == std::string_view::npos;
  };
  // The top-level comma-separated arguments of `head(...)`, else nothing.
  const auto split = [](std::string_view s, std::string_view head) -> std::optional<std::vector<std::string_view>> {
    if (!s.starts_with(head) || s.size() < head.size() + 2 || s[head.size()] != '(' || s.back() != ')') return {};
    const auto body = s.substr(head.size() + 1, s.size() - head.size() - 2);
    std::vector<std::string_view> parts;
    std::size_t depth = 0, begin = 0;
    for (std::size_t i = 0; i < body.size(); ++i) {
      if (body[i] == '(') ++depth;
      else if (body[i] == ')') { if (depth == 0) return {}; --depth; }
      else if (body[i] == ',' && depth == 0) { parts.push_back(body.substr(begin, i - begin)); begin = i + 1; }
    }
    if (depth != 0) return {};
    parts.push_back(body.substr(begin));
    return parts;
  };
  const auto open = text.find('(');
  if (open == std::string_view::npos || open == 0) return std::nullopt;
  const auto op = text.substr(0, open);
  const auto args = split(text, op);
  if (!args || args->size() != 2) return std::nullopt;
  ElementFunctionText result{std::string(op), {}, {}, {}, {}, true};
  const bool left_lin = (*args)[0].starts_with("lin(");
  const auto lin = split(left_lin ? (*args)[0] : (*args)[1], "lin");
  const auto constant = left_lin ? (*args)[1] : (*args)[0];
  if (!lin || lin->size() != 3 || !integer((*lin)[0]) || !integer((*lin)[1]) || !integer(constant) ||
      (*lin)[2].empty())
    return std::nullopt;
  result.k = (*lin)[0];
  result.a = (*lin)[1];
  result.inner = (*lin)[2];
  result.constant = constant;
  result.constant_right = left_lin;
  return result;
}

struct SymbolicSolverOptions final {
  // Budget per pair across its environment and overlap checks, in z3 resource units (the solver
  // parameter "rlimit"); must be positive. A step count, not a time limit, so the answer does not
  // depend on machine load. The default is above the 73,049 units of the largest pair the
  // examples resolved when this budget was calibrated.
  unsigned rlimit = 100000;
  // A pair query of the race check (mayOverlap) whose answer is unknown because rlimit ran out is
  // asked again with the budget doubled, up to the solver's 32-bit maximum, then once with no
  // budget (only the run's time limit stops it): its unknown would end the memory analysis
  // inconclusive, so no budget may decide it (work_bounds.h). A z3 answer within a budget is the
  // answer at any larger budget, so only unknowns pay; an unknown for another reason (z3
  // incomplete) is not retried. The cross-unit pass's family queries keep rlimit (their unknown
  // restarts the launch per unit, an exact route), and so does the invariant consistency check (its
  // unknown is not used as a result).

  friend bool operator==(const SymbolicSolverOptions&, const SymbolicSolverOptions&) = default;
};

struct SymbolicAddressStats final {
  // Pairs the constant model left Unknown and this model refined.
  std::size_t refined = 0;
  std::size_t cache_hits = 0;
  std::size_t layer0_disjoint = 0;
  // Decided from the address-invariant environment or a constant offset
  // difference, without calling the solver.
  std::size_t ground_disjoint = 0;
  std::size_t ground_overlap = 0;
  // The offset difference is a constant plus a multiple of its coefficients'
  // gcd, and no such value lies in the overlap interval.
  std::size_t congruence_disjoint = 0;
  // Two different elements of one injective input object, with opposite
  // coefficients, differ by at least the coefficient.
  std::size_t injective_disjoint = 0;
  std::size_t solver_queries = 0;
  std::size_t solver_unsat = 0;
  std::size_t solver_sat = 0;
  std::size_t solver_unknown = 0;
  // Retries of pair queries with a doubled budget (SymbolicSolverOptions::rlimit), and the queries
  // that needed at least one (counted in solver_queries once; the last answer is the one counted).
  std::size_t solver_unknown_retries = 0, solver_retried_queries = 0;

  friend bool operator==(const SymbolicAddressStats&, const SymbolicAddressStats&) = default;
};

// Symbolic dynamic-address overlap (dynamic.pdf, layers 0 and 2).
//
// Addresses are allocation-tagged affine forms over interned atoms. Pairs the
// constant model decides (resolved constant footprints, registers, constant
// allocation separation) keep its exact answers and candidate streams. Pairs
// it leaves Unknown are refined by allocation separation (layer 0) and by a
// ground SMT query over the address-invariant environment Gamma (layer 2).
// Disjoint holds for every valuation satisfying Gamma; inconclusive queries
// stay Unknown. See docs/assumptions.md for the binding and invariant formats.
class SymbolicAddressModel final : public MemoryModel {
 public:
  // `address_invariants` is a JSON array of Gamma constraints (default empty).
  // `tensor_properties` are normalized input records (object, element_type, lower_bound,
  // upper_bound, injective); they bound the TensorPropertySymbol lookups (default none).
  explicit SymbolicAddressModel(const std::vector<ConstantAddressBinding>& bindings,
                                std::string_view address_invariants = "[]",
                                SymbolicSolverOptions solver = {},
                                std::size_t cache_capacity = 4096,
                                std::string_view tensor_properties = "[]",
                                std::string_view table_atoms = "[]");
  ~SymbolicAddressModel() override;
  SymbolicAddressModel(SymbolicAddressModel&&) noexcept;
  SymbolicAddressModel& operator=(SymbolicAddressModel&&) noexcept;
  SymbolicAddressModel(const SymbolicAddressModel&) = delete;
  SymbolicAddressModel& operator=(const SymbolicAddressModel&) = delete;

  [[nodiscard]] std::optional<MemoryAnalysisError> validate() const override;
  [[nodiscard]] OverlapResult mayOverlap(const MemoryAccess& first,
                                         const MemoryAccess& second) override;
  // Streams come from the constant model: they retain every pair it leaves
  // Unknown, a superset of the pairs this model does not prove disjoint.
  [[nodiscard]] std::unique_ptr<MemoryStorageFilter> storageFilter(
      MemoryAccessView accesses) override;
  [[nodiscard]] std::unique_ptr<MemoryConflictCandidates> conflictCandidates(
      MemoryAccessView accesses) override;
  [[nodiscard]] std::unique_ptr<MemoryConflictCandidates> conflictOrder(
      MemoryAccessView accesses, std::span<const std::size_t> ranks) override;
  [[nodiscard]] std::unique_ptr<MemoryConflictCandidates> conflictCandidatesWithExemptions(
      MemoryAccessView accesses, std::span<const std::size_t> ranks,
      std::span<const AccessId> exempt_writes) override;

  [[nodiscard]] const ConstantAddressModel& constantModel() const noexcept;
  [[nodiscard]] std::optional<FamilyFootprint> familyFootprint(const MemoryAccessFamily&) override;
  [[nodiscard]] std::optional<FamilyStorage> familyStorage(const MemoryAccessFamily&) override;
  // Also a TMA region whose offset's symbolic part is tensor-property lookups (region_axes set).
  [[nodiscard]] std::optional<FamilyFootprint> crossUnitFootprint(const MemoryAccessFamily&) override;
  // Footprints whose symbolic suffix is tensor-property lookups (FamilyFootprint::gathers): each
  // family is its lowest member's address plus one progression axis, decided like a pair of
  // bindings. Unknown when either footprint has another suffix or is not affine.
  [[nodiscard]] OverlapResult translatedFamilyOverlap(const MemoryAccessFamily& a, const FamilyFootprint& x,
                                                      const MemoryAccessFamily& b, const FamilyFootprint& y) override;
  // A table lookup's exact value at `arg` (class mode's fixed tables, `table_atoms`).
  [[nodiscard]] std::optional<address_solver::Int> lookupValue(const GatherTerm& term,
                                                               address_solver::Int arg) override;
  // A uniform lookup's range: a plain element's stated bounds, or an element function's exact image
  // over its element's bounds (its definition fixes it; a stated bound must contain that image).
  // An injective element needs at least `instances` values. Nullopt otherwise.
  [[nodiscard]] std::optional<std::pair<address_solver::Int, address_solver::Int>> lookupRange(
      const GatherTerm& term, std::size_t instances) override;
  [[nodiscard]] SymbolicAddressStats stats() const noexcept;
  // Whether this build links an SMT backend, and its name ("z3" or "unavailable").
  [[nodiscard]] static bool SolverAvailable() noexcept;
  [[nodiscard]] static const char* SolverName() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sentryward::algorithm
