#include "sentryward/value_ir/mma_descriptor.h"

namespace sentryward::value_ir {
namespace {
[[noreturn]] void Fail(std::string message) {
  throw LayoutError(std::move(message));
}
}  // namespace

MmaDescriptor DecodeMmaDescriptor(std::string_view kind, std::uint64_t value) {
  if (kind != "tf32" && kind != "f16" && kind != "f8f6f4" && kind != "i8")
    Fail("unsupported MMA kind");
  if (value > 0xffffffffULL ||
      (value & ((1ULL << 6) | (1ULL << 23) | (7ULL << 29))))
    Fail("MMA descriptor has reserved bits set or exceeds u32");
  const auto dtype = (value >> 4) & 3;
  unsigned d_bits = 0;
  if (kind == "tf32" && dtype == 1)
    d_bits = 32;
  if ((kind == "f16" || kind == "f8f6f4") && dtype <= 1)
    d_bits = dtype ? 32 : 16;
  if (kind == "i8" && dtype == 2)
    d_bits = 32;
  if (!d_bits)
    Fail("invalid MMA destination type");
  auto input_bits = [&](unsigned code) -> unsigned {
    if (kind == "tf32" && code == 2)
      return 32;
    if (kind == "f16" && code <= 1)
      return 16;
    if (kind == "i8" && code <= 1)
      return 8;
    if (kind == "f8f6f4") {
      if (code <= 1)
        return 8;
      if (code == 3 || code == 4)
        return 6;
      if (code == 5)
        return 4;
    }
    Fail("invalid MMA input type");
  };
  const auto m = static_cast<unsigned>((value >> 24) & 31) << 4;
  const auto n = static_cast<unsigned>((value >> 17) & 63) << 3;
  if (!m || !n)
    Fail("MMA descriptor has a zero dimension");
  MmaDescriptor descriptor{std::string(kind),
                           m,
                           n,
                           d_bits,
                           input_bits((value >> 7) & 7),
                           input_bits((value >> 10) & 7),
                           value & (1ULL << 15) ? "mn" : "k",
                           value & (1ULL << 16) ? "mn" : "k",
                           (kind == "tf32"  ? 8U
                            : kind == "f16" ? 16U
                                            : 32U) *
                               (value & 4 ? 2U : 1U),
                           bool(value & 4)};
  descriptor.sparse_selector = static_cast<std::uint32_t>(value & 3);
  descriptor.saturate = value & (1ULL << 3);
  descriptor.a_format = static_cast<std::uint32_t>((value >> 7) & 7);
  descriptor.b_format = static_cast<std::uint32_t>((value >> 10) & 7);
  descriptor.negate_a = value & (1ULL << 13);
  descriptor.negate_b = value & (1ULL << 14);
  return descriptor;
}
MmaDescriptor DecodeBlockScaledDescriptor(std::uint64_t value, std::string_view kind) {
  if (value > UINT32_MAX) Fail("block-scaled descriptor must be u32");
  if (kind == "mxf4" || kind == "mxf4nvf4") {
    if (value & (0xbULL | (1ULL << 6) | (3ULL << 15) | (1ULL << 31)))
      Fail("packed FP4 requires K-major operands and zero reserved bits");
    // PTX ISA instruction descriptor for these kinds: atype bits 7-9, btype bits 10-11,
    // sparsity version bit 12 (v1 = 2:4, sm_107a only; not modeled).
    if (((value >> 7) & 7) != 1 || ((value >> 10) & 3) != 1)
      Fail("packed FP4 operands must use E2M1");
    if (value & (1ULL << 12)) Fail("packed FP4 SparsityVersion v1 is not modeled");
    if (kind == "mxf4") {
      if (!(value & (1ULL << 23))) Fail("MXF4 scale type must be UE8M0");
      if (value & ((1ULL << 4) | (1ULL << 29))) Fail("block32 scale IDs must be 0 or 2");
    } else if (value & ((3ULL << 4) | (3ULL << 29))) Fail("block16 scale IDs must be zero");
    const auto standard = (value & ~((1ULL << 23) | (7ULL << 7) | (7ULL << 10) |
                                    (3ULL << 4) | (3ULL << 29))) |
        (1ULL << 4) | (5ULL << 7) | (5ULL << 10);
    auto result = DecodeMmaDescriptor("f8f6f4", standard);
    result.kind = kind; result.k = (value & 4) ? 128 : 64;
    return result;
  }
  if (kind != "mxf8f6f4") Fail("unsupported block-scaled kind");
  if (value & (8ULL | (1ULL << 6) | (7ULL << 24) | (1ULL << 31)) ||
      ((value & 3) && !(value & 4))) Fail("unsupported block-scaled descriptor layout");
  if (!(value & (1ULL << 23))) Fail("MXF8 scale type must be UE8M0");
  const auto standard = (value & ~((3ULL << 4) | (1ULL << 23) | (3ULL << 29))) | (1ULL << 4);
  auto result = DecodeMmaDescriptor("f8f6f4", standard);
  result.kind = "mxf8f6f4";
  return result;
}
}  // namespace sentryward::value_ir
