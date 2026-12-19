#pragma once

namespace sentryward {

// A visitor built from several callables, for std::visit over a variant.
template <typename... Visitors>
struct Overloaded : Visitors... {
  using Visitors::operator()...;
};

template <typename... Visitors>
Overloaded(Visitors...) -> Overloaded<Visitors...>;

}  // namespace sentryward
