#pragma once
#include "checker.hpp"

namespace rg {
// Proof by cases on every point of one output coordinate, for a select chain over that coordinate.
// A reference that loops over tiles (chunks, blocks) and concatenates the per-tile results is, for
// an output family whose tile coordinate v is symbolic (the kernel's lifted CTA/class coordinate),
// a chain select(g_0(v, .) , A_0, select(g_1(v, .), A_1, ...)) with one arm per tile, while the kernel
// is one formula in v. OutputGuardSplit (output_guard_split.hpp) splits one guard (two intervals, or
// at most 16 points); this rule splits v into all points of its integer domain when the root of a
// side is a chain of at least two selects whose first condition depends on v: each part restricts
// both sides to v = k (Checker::restrict_axis, a capture-safe substitution; the chain's guards then
// fold), and the caller proves each part. The points partition v's domain, so equal parts make
// equal families. Exact; no premise. Candidate v: the output coordinate of the first condition with
// the smallest domain, at most max_points values. Cost: per family at most max_points restrictions
// of each side (O(nodes that depend on v) each) plus the caller's per-part proofs; only for families
// every other route left unproved.
class OutputChainSplit {
  Checker &checker;
  Arena &arena;

public:
  static constexpr unsigned max_points = 1024;
  static constexpr unsigned min_chain = 2;
  struct Part { Id left = invalid, right = invalid; Z point = 0; };
  explicit OutputChainSplit(Checker &owner) : checker(owner), arena(owner.arena) {}

  // The coordinate to split: an output coordinate with an integer domain of at most max_points
  // values that the first condition of a root select chain (>= min_chain selects) depends on and that
  // decides it: the condition restricted to either end of the coordinate's domain is a constant (the
  // tile coordinate of a per-tile chain, not a row inside the tile). Smallest domain first.
  // The root may also be a sum: a value assembled from several per-tile chains over
  // the same coordinate, e.g. two nibbles selected by imod(n, 4) and packed as lo + 16 hi. Its first
  // term that is such a chain names the coordinate; the split itself restricts the whole sum.
  // `chain_length`: the least number of selects of the root chain (min_chain for this route; the max-tree
  // route's cases on a split coordinate also accept one select, a two-way split).
  Id chain_axis(Id root, unsigned chain_length = min_chain) {
    const auto chain = [&](Id x) {
      unsigned length = 0;
      for (; arena.nodes[x].op == "select" && arena.nodes[x].args.size() == 3 && length < chain_length; x = arena.nodes[x].args[2])
        ++length;
      return length >= chain_length;
    };
    if (!chain(root)) {
      const auto &n = arena.nodes[root];
      if (n.op != "add") return invalid;
      const auto found = std::find_if(n.args.begin(), n.args.end(), chain);
      if (found == n.args.end()) return invalid;
      root = *found;
    }
    const Id condition = arena.nodes[root].args[0];
    std::vector<std::pair<Z, Id>> candidates;
    for (Id v : arena.nodes[condition].free) {
      const auto &n = arena.nodes[v];
      if (n.op != "var" || !n.tag.starts_with("output:") || !n.bounds || n.bounds->first.denominator() != 1 ||
          n.bounds->second.denominator() != 1 || n.bounds->first > n.bounds->second) continue;
      const Z points = n.bounds->second.numerator() - n.bounds->first.numerator() + 1;
      if (points < 2 || points > Z(sentryward::work_bounds::RouteBound(max_points))) { if (points >= 2) sentryward::work_bounds::Hit(); continue; }
      candidates.emplace_back(points, v);
    }
    std::sort(candidates.begin(), candidates.end());
    // The condition, or a factor of a conjunction (a product of conditions) that reads v alone: a
    // per-row chain over a symbolic slot, (slot == idx[t]) x (row == r), is decided on its row factor.
    // The choice of v only selects the split; every split is exact.
    std::vector<Id> deciders{condition};
    if (arena.nodes[condition].op == "mul" && arena.nodes[condition].args.size() <= 8)
      for (Id factor : arena.nodes[condition].args) deciders.push_back(factor);
    for (const auto &[points, v] : candidates) {
      const auto &bounds = *arena.nodes[v].bounds;
      for (Id decider : deciders) {
        const auto &free = arena.nodes[decider].free;
        if (decider != condition && (free.size() != 1 || *free.begin() != v)) continue;
        if (arena.value(checker.restrict_axis(decider, v, arena.constant(bounds.first))) &&
            arena.value(checker.restrict_axis(decider, v, arena.constant(bounds.second))))
          return v;
      }
    }
    return invalid;
  }
  // The axis to split for (left, right), or invalid.
  Id split_axis(Id left, Id right, unsigned chain_length = min_chain) {
    const Id v = chain_axis(left, chain_length);
    return v != invalid ? v : chain_axis(right, chain_length);
  }
  // Every point of the output coordinates free in (left, right) when their domains' product is at
  // most max_nested_points: both sides restricted to each point (the points partition the product).
  static constexpr unsigned max_nested_points = 64;
  std::optional<std::vector<std::pair<Id, Id>>> points(Id left, Id right) {
    std::vector<Id> axes;
    std::set_union(arena.nodes[left].free.begin(), arena.nodes[left].free.end(), arena.nodes[right].free.begin(),
                   arena.nodes[right].free.end(), std::back_inserter(axes));
    std::vector<Id> outputs; Z product = 1;
    for (Id v : axes) {
      const auto &n = arena.nodes[v];
      if (n.op != "var" || !n.tag.starts_with("output:")) continue;
      if (!n.bounds || n.bounds->first.denominator() != 1 || n.bounds->second.denominator() != 1 ||
          n.bounds->first > n.bounds->second) return {};
      product *= n.bounds->second.numerator() - n.bounds->first.numerator() + 1;
      if (product > Z(sentryward::work_bounds::RouteBound(max_nested_points))) { sentryward::work_bounds::Hit(); return {}; }
      outputs.push_back(v);
    }
    if (outputs.empty()) return {};
    std::vector<Z> at;
    for (Id v : outputs) at.push_back(arena.nodes[v].bounds->first.numerator());
    std::vector<std::pair<Id, Id>> result;
    for (;;) {
      Id l = left, r = right;
      for (size_t j = 0; j < outputs.size(); ++j) {
        const Id value = arena.constant(Q(at[j]));
        l = checker.restrict_axis(l, outputs[j], value);
        r = checker.restrict_axis(r, outputs[j], value);
      }
      result.emplace_back(l, r);
      size_t j = 0;
      while (j < outputs.size() && at[j] == arena.nodes[outputs[j]].bounds->second.numerator()) {
        at[j] = arena.nodes[outputs[j]].bounds->first.numerator(); ++j;
      }
      if (j == outputs.size()) break;
      ++at[j];
    }
    return result;
  }
  // Both sides restricted to axis = k.
  Part part(Id left, Id right, Id v, const Z &k) {
    const Id value = arena.constant(Q(k));
    return {checker.restrict_axis(left, v, value), checker.restrict_axis(right, v, value), k};
  }
};
} // namespace rg
