#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace sentryward {

// Throws std::invalid_argument carrying `message` unless `condition` holds.
inline void require(bool condition, std::string_view message) {
  if (!condition) throw std::invalid_argument(std::string(message));
}

}  // namespace sentryward
