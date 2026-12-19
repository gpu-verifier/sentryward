#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace sentryward::value_ir {
// A PTX layout or instruction descriptor that cannot be decoded exactly: `code` is the report's
// reason, `details` its evidence.
class LayoutError : public std::runtime_error {
public:
  std::string code;
  nlohmann::json details = nlohmann::json::object();
  explicit LayoutError(std::string message, std::string reason = "unsupported_memory_layout", nlohmann::json evidence = nlohmann::json::object())
      : std::runtime_error(std::move(message)), code(std::move(reason)), details(std::move(evidence)) {}
};
struct MmaDescriptor {
  std::string kind;
  std::uint32_t m{}, n{}, d_element_bits{}, a_element_bits{}, b_element_bits{};
  std::string a_major, b_major;
  std::uint32_t k{};
  bool sparse{};
  // Raw instruction-descriptor fields: sparsity selector (bits 0-1), saturate (bit 3), A and B
  // format codes (bits 7-9 and 10-12), negate A and negate B (bits 13 and 14). For a
  // block-scaled descriptor these are the fields of its standard f8f6f4 form.
  std::uint32_t sparse_selector{};
  bool saturate{};
  std::uint32_t a_format{}, b_format{};
  bool negate_a{}, negate_b{};
};
// The tcgen05.mma instruction descriptor of `kind` (tf32, f16, f8f6f4 or i8). Throws LayoutError.
[[nodiscard]] MmaDescriptor DecodeMmaDescriptor(std::string_view kind,
                                                std::uint64_t value);
// A block-scaled instruction descriptor (mxf4, mxf4nvf4, mxf8f6f4) as its standard f8f6f4 form.
// Throws LayoutError.
[[nodiscard]] MmaDescriptor DecodeBlockScaledDescriptor(std::uint64_t value, std::string_view kind);
}  // namespace sentryward::value_ir
