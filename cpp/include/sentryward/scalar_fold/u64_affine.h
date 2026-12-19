#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace sentryward::scalar_fold {

// An affine form over lexical index levels in the u64 ring: constant + sum of coefficient * index,
// with exact wraparound. Zero coefficients are not stored.
struct U64Affine {
  std::uint64_t constant = 0;
  std::map<std::uint32_t,std::uint64_t> coefficients;
};

// `a operation b` for Add, Subtract, or Multiply with at least one constant side; nullopt for any
// other operation and for a product of two non-constant forms.
inline std::optional<U64Affine> combineAffine(std::string_view operation,U64Affine a,U64Affine b) {
  if(operation=="Multiply") {
    if(!a.coefficients.empty() && !b.coefficients.empty())return {};
    if(a.coefficients.empty())std::swap(a,b);
    a.constant*=b.constant;
    for(auto& [index,coefficient]:a.coefficients)coefficient*=b.constant;
  } else if(operation=="Add" || operation=="Subtract") {
    const auto sign=operation=="Add"?std::uint64_t{1}:UINT64_MAX;
    a.constant+=sign*b.constant;
    for(auto [index,coefficient]:b.coefficients)a.coefficients[index]+=sign*coefficient;
  } else return {};
  std::erase_if(a.coefficients,[](const auto& entry){return entry.second==0;});
  return a;
}

} // namespace sentryward::scalar_fold
