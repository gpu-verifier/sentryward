#pragma once
#include <charconv>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include "sentryward/scalar_fold/graph.h"

namespace sentryward::scalar_fold {
// Index levels [0,shape.size()) bind output coordinates; inner Folds follow them.
struct OutputFamily {
  std::string allocation;
  std::uint64_t offset=0, element_bytes=0;
  std::vector<std::uint64_t> shape, strides_bytes;
  Ref body;
};
// A box of tensor coordinates: start[i] <= index_i < stop[i] on every axis i.
struct CoordinateBox {
  std::vector<std::uint64_t> start, stop;
};
// The bytes an equivalence binding compares in one allocation: element_bytes
// wide elements at offset + sum_i index_i * strides_bytes[i], index_i < shape[i],
// except the elements inside a box of `uncompared` (the binding tensor's
// per-element "uncompared" boxes; empty: every element is compared).
struct ComparedOutput {
  std::uint64_t offset=0, element_bytes=0;
  std::vector<std::uint64_t> shape, strides_bytes;
  std::vector<CoordinateBox> uncompared;
};
// The coordinates of a tensor of `shape` that lie in no box of `uncompared`, as
// pairwise disjoint boxes (box subtraction: each box B splits a remaining box P
// into at most two pieces per axis, P's parts below and above B on that axis,
// and drops P's part inside B). The caller checks that every box has the
// tensor's rank and start < stop <= shape. nullopt when the pieces would exceed
// `limit`. O(boxes x pieces x rank).
inline std::optional<std::vector<CoordinateBox>> comparedBoxes(const std::vector<std::uint64_t>& shape,
    const std::vector<CoordinateBox>& uncompared, std::size_t limit = 4096) {
  std::vector<CoordinateBox> pieces{{std::vector<std::uint64_t>(shape.size(), 0), shape}};
  for (const auto& box : uncompared) {
    std::vector<CoordinateBox> next;
    for (auto piece : pieces) {
      bool meets = true;
      for (std::size_t i = 0; i < shape.size() && meets; ++i)
        meets = piece.start[i] < box.stop[i] && box.start[i] < piece.stop[i];
      if (!meets) { next.push_back(std::move(piece)); continue; }
      for (std::size_t i = 0; i < shape.size(); ++i) {
        if (piece.start[i] < box.start[i]) {
          auto below = piece; below.stop[i] = box.start[i]; next.push_back(std::move(below));
          piece.start[i] = box.start[i];
        }
        if (piece.stop[i] > box.stop[i]) {
          auto above = piece; above.start[i] = box.stop[i]; next.push_back(std::move(above));
          piece.stop[i] = box.stop[i];
        }
      }
      if (next.size() > limit) return std::nullopt;
    }
    pieces = std::move(next);
  }
  return pieces;
}

// An output at a symbolic position (index-function memory): its body is the
// Operation kPlacementOperation(value, atom_1, ..., atom_k) of the value's type, and
// its bytes lie at the family offset + sum(coefficient_j x atom_j). Each atom is an
// integer InputValue of a read-only tensor_properties input whose elements lie in
// [lower_j, upper_j] (trusted premises). The attributes list "coefficient,lower,upper"
// per atom, ';'-separated. This is a placement annotation for the comparison
// adapter, which removes it; it is never a value of any other consumer.
inline constexpr std::string_view kPlacementOperation = "SymbolicPlacement";
struct PlacementTerm {
  std::int64_t coefficient = 0, lower = 0, upper = 0;
};
inline std::string placementAttributes(std::span<const PlacementTerm> terms) {
  std::string text;
  for (const auto& term : terms) {
    if (!text.empty()) text += ';';
    text += std::to_string(term.coefficient) + ',' + std::to_string(term.lower) + ',' + std::to_string(term.upper);
  }
  return text;
}
inline std::optional<std::vector<PlacementTerm>> parsePlacementAttributes(std::string_view text) {
  std::vector<PlacementTerm> terms;
  while (!text.empty()) {
    const auto end = text.find(';');
    auto item = text.substr(0, end);
    PlacementTerm term;
    std::int64_t* fields[] = {&term.coefficient, &term.lower, &term.upper};
    for (unsigned i = 0; i < 3; ++i) {
      const auto parsed = std::from_chars(item.data(), item.data() + item.size(), *fields[i]);
      if (parsed.ec != std::errc{}) return std::nullopt;
      item.remove_prefix(std::size_t(parsed.ptr - item.data()));
      if (i < 2) {
        if (item.empty() || item.front() != ',') return std::nullopt;
        item.remove_prefix(1);
      }
    }
    if (!item.empty() || !term.coefficient || term.lower > term.upper) return std::nullopt;
    terms.push_back(term);
    if (end == std::string_view::npos) break;
    text.remove_prefix(end + 1);
    if (text.empty()) return std::nullopt;
  }
  if (terms.empty()) return std::nullopt;
  return terms;
}
}
