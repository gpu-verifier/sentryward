#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace sentryward::algorithm {

// Overflow-checked translation of the 32-bit binding fields of compressed records
// (TemplateRecords codecs): a field of iteration `index` is base + index * delta.

// base + index * delta; nullopt when the result leaves the uint32 range.
inline std::optional<std::uint32_t> TranslateField(std::uint32_t base, std::int64_t delta,
                                                   std::size_t index) {
  if (delta >= 0) {
    const auto step = static_cast<std::uint64_t>(delta);
    if (step && index > (UINT32_MAX - base) / step) return {};
    return base + static_cast<std::uint32_t>(step * index);
  }
  const auto step = static_cast<std::uint64_t>(-(delta + 1)) + 1;
  if (index > base / step) return {};
  return base - static_cast<std::uint32_t>(step * index);
}

// value + i * x + j * y, computed exactly; nullopt when the result leaves the uint32 range.
inline std::optional<std::uint32_t> TranslateField(std::uint32_t value, std::int64_t x, std::size_t i,
                                                   std::int64_t y, std::size_t j) {
  __extension__ typedef __int128 Wide;
  const auto result = Wide(value) + Wide(x) * Wide(i) + Wide(y) * Wide(j);
  if (result < 0 || result > UINT32_MAX) return {};
  return static_cast<std::uint32_t>(result);
}

// An array field (a CompactVector of uint32) translated element by element by `delta`, which is
// empty when the array never moves; nullopt when the sizes differ or an element leaves the range.
template <class Values, class Deltas>
std::optional<Values> TranslateArray(const Values& base, const Deltas& delta, std::size_t index) {
  auto values = base;
  if (!delta.empty()) {
    if (delta.size() != values.size()) return {};
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto step = delta[i];
      if (!step || !index) continue;
      const auto magnitude = step > 0 ? std::uint64_t(step) : std::uint64_t(-(step + 1)) + 1;
      if (index > (step > 0 ? UINT32_MAX - values[i] : values[i]) / magnitude) return {};
    }
    if (index && std::any_of(delta.begin(), delta.end(), [](auto step) { return step != 0; }))
      values = values.transformed([&](std::size_t i, std::uint32_t value) {
        return static_cast<std::uint32_t>(value + delta[i] * std::int64_t(index));
      });
  }
  return values;
}

// An array field translated by i * a + j * b, element by element and exactly.
template <class Values, class Deltas>
std::optional<Values> TranslateArray(const Values& base, const Deltas& a, std::size_t i,
                                     const Deltas& b, std::size_t j) {
  auto values = base;
  const auto moves = [](const Deltas& delta, std::size_t index) {
    return index && std::any_of(delta.begin(), delta.end(), [](auto step) { return step != 0; });
  };
  const bool by_a = moves(a, i), by_b = moves(b, j);
  if ((by_a && a.size() != values.size()) || (by_b && b.size() != values.size())) return {};
  if (by_a || by_b) {
    for (std::size_t k = 0; k < values.size(); ++k)
      if (!TranslateField(values[k], by_a ? a[k] : 0, i, by_b ? b[k] : 0, j)) return {};
    values = values.transformed([&](std::size_t k, std::uint32_t value) {
      return *TranslateField(value, by_a ? a[k] : 0, i, by_b ? b[k] : 0, j);
    });
  }
  return values;
}

}  // namespace sentryward::algorithm
