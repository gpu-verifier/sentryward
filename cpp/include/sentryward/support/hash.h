#pragma once

#include <cstddef>

namespace sentryward {

// Boost-style hash combine with the 32-bit golden-ratio constant.
inline void HashCombine(std::size_t& seed,std::size_t value){seed^=value+0x9e3779b9+(seed<<6)+(seed>>2);}

// The same step with the 64-bit golden-ratio constant. It is a distinct function, not
// interchangeable with HashCombine: unordered iteration orders depend on which one a site uses.
inline void HashCombine64(std::size_t& seed,std::size_t value){
  seed^=value+0x9e3779b97f4a7c15ULL+(seed<<6)+(seed>>2);
}

} // namespace sentryward
