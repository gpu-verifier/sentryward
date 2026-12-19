#pragma once

#include <optional>

namespace sentryward {

// 128-bit integers hold every u64/s64 offset and small coefficient products exactly.
__extension__ typedef __int128 Int128;

// a + b; nullopt on overflow.
inline std::optional<Int128> CheckedAdd128(Int128 a, Int128 b) {
  Int128 result;
  if (__builtin_add_overflow(a, b, &result)) return std::nullopt;
  return result;
}

// a * b; nullopt on overflow.
inline std::optional<Int128> CheckedMul128(Int128 a, Int128 b) {
  Int128 result;
  if (__builtin_mul_overflow(a, b, &result)) return std::nullopt;
  return result;
}

// floor(a / b) for b > 0.
inline Int128 FloorDiv(Int128 a, Int128 b) {
  Int128 q = a / b;
  if (a % b != 0 && a < 0) --q;
  return q;
}

}  // namespace sentryward
