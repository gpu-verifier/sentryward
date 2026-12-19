#pragma once
// The names every reference-guided header uses: the JSON type, node ids, the string comparison of
// namespace rg and the comparison's exception types.
#include <climits>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace rg {
using J = nlohmann::json;
using Id = uint32_t;
constexpr Id invalid = UINT32_MAX;
// String/literal equality for all of namespace rg: libstdc++'s own
// operator==(const string&, const char*) formula, forced inline so that a
// literal's length folds; GCC otherwise calls one out-of-line copy (plus
// strlen) from large functions. As a non-template it is preferred over std's
// template for every rg string == literal, its reversed form and rewritten !=.
[[nodiscard, gnu::always_inline]] inline constexpr bool operator==(const std::string &lhs,
                                                                   const char *rhs) {
  return lhs.size() == std::char_traits<char>::length(rhs) &&
         !std::char_traits<char>::compare(lhs.data(), rhs, lhs.size());
}
// A null operand stays ill-formed (std's template cannot deduce from it).
bool operator==(const std::string &, std::nullptr_t) = delete;
struct Unsupported : std::runtime_error {
  std::string code = "expression_form_unsupported";
  J details = J::object();
  using runtime_error::runtime_error;
  Unsupported(std::string message, std::string diagnostic_code, J evidence)
      : runtime_error(std::move(message)), code(std::move(diagnostic_code)), details(std::move(evidence)) {}
};
// The kernel input contradicts the binding or the kernel (an uncompared-output declaration on a
// mapped output or on an allocation the kernel does not write): reported as invalid_input, never
// ignored.
struct InvalidInput : std::runtime_error {
  std::string code;
  J details = J::object();
  InvalidInput(std::string message, std::string diagnostic_code, J evidence)
      : runtime_error(std::move(message)), code(std::move(diagnostic_code)), details(std::move(evidence)) {}
};
struct Timeout : std::runtime_error {
  Timeout() : runtime_error("wall clock deadline") {};
};
} // namespace rg
