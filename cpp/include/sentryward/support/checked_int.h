#pragma once

#include <concepts>
#include <limits>
#include <type_traits>
#include <utility>

#include "sentryward/support/result.h"

namespace sentryward {

enum class CheckedArithmeticError {
  kOverflow,
  kUnderflow,
  kOutOfRange,
};

template <std::integral T>
  requires(!std::same_as<std::remove_cv_t<T>, bool>)
[[nodiscard]] constexpr Result<T, CheckedArithmeticError> CheckedAdd(T left,
                                                                     T right) {
  if constexpr (std::is_unsigned_v<T>) {
    if (right > std::numeric_limits<T>::max() - left) {
      return Fail(
          CheckedArithmeticError::kOverflow);
    }
  } else {
    if (right > 0 && left > std::numeric_limits<T>::max() - right) {
      return Fail(
          CheckedArithmeticError::kOverflow);
    }
    if (right < 0 && left < std::numeric_limits<T>::min() - right) {
      return Fail(
          CheckedArithmeticError::kUnderflow);
    }
  }
  return static_cast<T>(left + right);
}

template <std::integral T>
  requires(!std::same_as<std::remove_cv_t<T>, bool>)
[[nodiscard]] constexpr Result<T, CheckedArithmeticError> CheckedSubtract(
    T left, T right) {
  if constexpr (std::is_unsigned_v<T>) {
    if (left < right) {
      return Fail(
          CheckedArithmeticError::kUnderflow);
    }
  } else {
    if (right > 0 && left < std::numeric_limits<T>::min() + right) {
      return Fail(
          CheckedArithmeticError::kUnderflow);
    }
    if (right < 0 && left > std::numeric_limits<T>::max() + right) {
      return Fail(
          CheckedArithmeticError::kOverflow);
    }
  }
  return static_cast<T>(left - right);
}

template <std::integral To, std::integral From>
  requires(!std::same_as<std::remove_cv_t<To>, bool> &&
           !std::same_as<std::remove_cv_t<From>, bool>)
[[nodiscard]] constexpr Result<To, CheckedArithmeticError> CheckedCast(
    From value) {
  if (!std::in_range<To>(value)) {
    return Fail(
        CheckedArithmeticError::kOutOfRange);
  }
  return static_cast<To>(value);
}

}  // namespace sentryward
