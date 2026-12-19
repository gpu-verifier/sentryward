#pragma once

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <string_view>

namespace sentryward {

// `text` without leading and trailing std::isspace characters (in the C locale: space, \t, \n, \v,
// \f, \r).
[[nodiscard]] inline std::string_view TrimSpace(std::string_view text) {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
  return text;
}

// `text` without leading and trailing characters of `characters` (for example " \t\r\n").
[[nodiscard]] inline std::string_view TrimChars(std::string_view text, std::string_view characters) {
  const auto begin = text.find_first_not_of(characters);
  if (begin == text.npos) return {};
  return text.substr(begin, text.find_last_not_of(characters) - begin + 1);
}

// Whether `value` equals one of `values`.
[[nodiscard]] inline bool In(std::string_view value, std::initializer_list<std::string_view> values) noexcept {
  return std::find(values.begin(), values.end(), value) != values.end();
}

}  // namespace sentryward
