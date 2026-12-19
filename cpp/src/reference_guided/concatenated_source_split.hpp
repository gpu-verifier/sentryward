#pragma once
#include "checker.hpp"
#include "masked_sum_domain.hpp"

namespace rg {
// Rule (concatenated-source split): a Sum or Max Fold over an index range
// [0, n) whose body compares its index with a constant boundary b inside the range is the
// combination of the same Fold over the two sub-ranges [0, b) and [b, n):
//   sum_{s<n} f(s) = sum_{s<b} f(s) + sum_{t<n-b} f(t + b),
//   max(z, max_{s<n} f(s)) = max(max(z, max_{s<b} f(s)), max_{t<n-b} f(t + b)).
// The reference's torch.cat over the reduced dimension imports as select(s < b, f(s), g(s - b))
// (sentryward/_reference/lowering.py, aten.cat.default); on each sub-range the comparison is decided
// by the index's bounds (Arena::compare), so each part reads one source only, as a kernel that reads
// each source directly does.
// Exact: the reference's Sum and Max Folds are ideal-real reductions (as every reference reduction
// rule here: masked_sum_prefix, the linear reduction's coverage), so splitting a finite index range
// into two disjoint ranges is an identity for every body (associativity and commutativity of the
// real sum; of max). No rounding order is introduced or assumed: the kernel side is compared with the
// split value by the same proofs as with the unsplit one. Side conditions checked: the Fold is a
// well-formed Sum or Max (binder, integer count n >= 2); the boundary b is an integer with 0 < b < n,
// taken from a comparison lt/le/gt/ge whose operands are affine in the index with an exact constant
// remainder (masked_sum_detail::AffineRangeReader: slope != 0, low == high), so the comparison has
// one truth value on [0, b) and another on [b, n); comparisons inside a nested Fold that binds the
// same index are not read (they belong to that Fold). Each part is the original body with the index
// replaced by a value inside its domain [0, n): a fresh binder over [0, b - 1] (Checker::restrict_axis)
// or t + b with a fresh t over [0, n - b - 1], or the constant when the part has one index; every
// node is rebuilt by its constructor (Checker::reapply), and a node whose facts or bounds are copied
// keeps facts proved for a superset of the new values, so they stay true. A part with further
// boundaries is split again (at most max_parts parts per Fold, a route bound: a hit is recorded).
// Used only as an additional candidate: comparison.cpp runs it after every earlier route left the
// family unproved, on the reference value only, and restores the reduction vocabulary afterwards.
// Cost: one walk over the reference value's stored DAG per comparison (memoized across families);
// per Fold, one walk over its body's index-dependent nodes to find boundaries, and per split one
// rebuild of the index-dependent body nodes per part.
class ConcatenatedSourceSplit {
  Checker &checker;
  Arena &arena;
  static constexpr size_t max_parts = 16;
  // Rewritten values, shared by every family of one comparison (a node's result depends on the node).
  std::unordered_map<Id, Id> rewritten;
  // normalize_kernel's caches, one per vocabulary.
  std::map<std::set<Id>, decltype(Checker::opt_cache)> kernel_caches;
  uint64_t serial = 0;

  // A fresh integer binder over [0, last].
  Id fresh(const Z &last) {
    Id v;
    size_t before;
    do {
      before = arena.nodes.size();
      v = arena.var("concatenated-source-split:" + std::to_string(serial++), Q(0), Q(last));
    } while (v < before);
    return v;
  }

  // The smallest boundary b, 0 < b < count, of a comparison of the index with a constant in body;
  // nothing when there is none. Nodes that do not depend on the index and Fold bodies that bind it
  // are not entered.
  std::optional<Z> boundary(Id body, Id axis, const Z &count) {
    masked_sum_detail::AffineRangeReader reader(arena, axis);
    std::unordered_set<Id> seen;
    std::vector<Id> todo{body};
    std::optional<Z> best;
    while (!todo.empty()) {
      arena.check();
      const Id id = todo.back(); todo.pop_back();
      if (!seen.insert(id).second || !arena.depends(id, axis)) continue;
      const auto &n = arena.nodes[id];
      if (n.op == "fold" && n.data.size() == 2 && n.data[0] == Q(axis)) {
        if (!n.args.empty()) todo.push_back(n.args[0]);  // the seed only
        continue;
      }
      if (n.op == "compare" && n.args.size() == 2 &&
          (n.tag == "lt" || n.tag == "le" || n.tag == "gt" || n.tag == "ge")) {
        const auto left = reader.read(n.args[0]), right = reader.read(n.args[1]);
        if (left && right) {
          // difference slope * s + c, compared with 0
          const Q slope = left->slope - right->slope;
          if (slope != 0 && left->low == left->high && right->low == right->high) {
            const Q c = left->low - right->low;
            std::string p = n.tag;
            const Q x = -c / slope;  // s p' x, p' the predicate with its direction flipped for slope < 0
            if (slope < 0) p = Arena::reverse_comparison(p);
            // s < x and s >= x change at ceil(x); s <= x and s > x at floor(x) + 1.
            const Z b = (p == "lt" || p == "ge") ? Z(-floorq(-x)) : Z(floorq(x) + 1);
            if (b > 0 && b < count && (!best || b < *best)) best = b;
            ++arena.stats["concatenated_source_split_comparisons"];
          }
        }
      }
      for (Id x : n.args) todo.push_back(x);
    }
    return best;
  }

  // root with the free index axis replaced by value, a value inside axis's domain. Not memoized
  // across calls; a Fold that binds axis is not entered. Every node is rebuilt by its constructor.
  Id substitute(Id root, Id axis, Id value) {
    std::unordered_map<Id, Id> memo;
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    while (!todo.empty()) {
      arena.check();
      auto [id, ready] = todo.back(); todo.pop_back();
      if (memo.contains(id)) continue;
      if (id == axis) { memo.emplace(id, value); continue; }
      if (!arena.depends(id, axis)) { memo.emplace(id, id); continue; }
      const auto &n = arena.nodes[id];
      const bool shadow = n.op == "fold" && n.args.size() == 2 && n.data.size() == 2 && n.data[0] == Q(axis);
      if (!ready) {
        todo.emplace_back(id, true);
        for (size_t j = 0; j < n.args.size(); ++j)
          if (!(shadow && j == 1) && !memo.contains(n.args[j])) todo.emplace_back(n.args[j], false);
        continue;
      }
      std::vector<Id> args;
      args.reserve(n.args.size());
      for (size_t j = 0; j < n.args.size(); ++j) args.push_back(shadow && j == 1 ? n.args[j] : memo.at(n.args[j]));
      memo.emplace(id, checker.reapply(id, args));
    }
    return memo.at(root);
  }

  // The part of a Fold (seed, body over axis) on [first, first + count).
  Id part(Id seed, Id body, Id axis, const Z &first, const Z &count, bool maximum, size_t &parts) {
    const std::string tag = maximum ? "Max" : "Sum";
    Id value;
    if (count == 1) {
      value = substitute(body, axis, arena.constant(Q(first)));
      value = maximum ? arena.maximum({seed, value}) : arena.add({seed, value});
    } else {
      const Id t = fresh(count - 1);
      const Id rebuilt = first == 0 ? checker.restrict_axis(body, axis, t)
                                    : substitute(body, axis, arena.add({t, arena.constant(Q(first))}));
      const Id fold = arena.intern("fold", {seed, rebuilt}, {Q(t), Q(count)}, tag,
                               checker.reduction_facts(seed, rebuilt, t, count, maximum));
      value = split(fold, parts);
    }
    return value;
  }

  // A Fold split at its smallest boundary, its parts split again; the Fold itself when it has none.
  Id split(Id id, size_t &parts) {
    const auto &n = arena.nodes[id];
    if (n.op != "fold" || n.args.size() != 2 || n.data.size() != 2 || (n.tag != "Sum" && n.tag != "Max") ||
        n.data[0].denominator() != 1 || n.data[1].denominator() != 1 || n.data[0] < 0 ||
        n.data[0] >= Q(arena.nodes.size()) || n.data[1] < 2)
      return id;
    const Id axis = n.data[0].numerator().convert_to<Id>();
    const Z count = n.data[1].numerator();
    const Id seed = n.args[0], body = n.args[1];
    const bool maximum = n.tag == "Max";
    if (arena.nodes[axis].op != "var" || arena.depends(seed, axis)) return id;
    const auto b = boundary(body, axis, count);
    if (!b) return id;
    // The part limit is a route bound (work_bounds.h): a Fold whose split would exceed it keeps its
    // remaining range unsplit and records the hit, so the family is compared again at a larger scale.
    if (sentryward::work_bounds::Over(parts + 1, max_parts)) return id;
    ++parts;
    ++arena.stats["concatenated_source_splits"];
    const Id lower = part(seed, body, axis, Z(0), *b, maximum, parts);
    const Id neutral = maximum ? arena.infinity(-1) : arena.zero;
    const Id upper = part(neutral, body, axis, *b, count - *b, maximum, parts);
    return maximum ? arena.maximum({lower, upper}) : arena.add({lower, upper});
  }

public:
  std::string last_failure;
  explicit ConcatenatedSourceSplit(Checker &owner) : checker(owner), arena(owner.arena) {}
  // The optimized side normalized under the current reduction vocabulary (Checker::active_specs) with this route's own
  // normalization cache for that vocabulary, kept across the families of the comparison segment: an entry of
  // Checker::opt_cache is valid for exactly the vocabulary it was computed under (Checker::normalize clears the cache
  // when the vocabulary changes), so a later family with the same vocabulary reuses it, as the base routes reuse
  // opt_cache across families. One cache per vocabulary the route meets (the split reference's, and the empty one of
  // the value normalized once more), so the two do not clear each other. Same values as Checker::normalize(x).
  Id normalize_kernel(Id x) {
    auto &cache = kernel_caches[checker.active_specs];
    struct Swap {
      Checker &c; decltype(Checker::opt_cache) &mine;
      Swap(Checker &checker, decltype(Checker::opt_cache) &own) : c(checker), mine(own) {
        std::swap(c.opt_cache, mine); c.opt_cache_vocabulary = c.active_specs;
      }
      ~Swap() { std::swap(c.opt_cache, mine); }
    } swap(checker, cache);
    return checker.normalize(x);
  }
  // root with every Sum or Max Fold that compares its index with a constant boundary inside its
  // range split at its boundaries (bottom-up, so nested Folds are split first); root itself when
  // there is none.
  Id rewrite(Id root) {
    last_failure.clear();
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    while (!todo.empty()) {
      arena.check();
      auto [id, ready] = todo.back(); todo.pop_back();
      if (rewritten.contains(id)) continue;
      const auto &n = arena.nodes[id];
      if (n.args.empty()) { rewritten.emplace(id, id); continue; }
      if (!ready) {
        todo.emplace_back(id, true);
        for (Id x : n.args) if (!rewritten.contains(x)) todo.emplace_back(x, false);
        continue;
      }
      std::vector<Id> args;
      args.reserve(n.args.size());
      bool changed = false;
      for (Id x : n.args) { args.push_back(rewritten.at(x)); changed |= args.back() != x; }
      Id result = changed ? checker.reapply(id, args) : id;
      size_t parts = 0;
      result = split(result, parts);
      rewritten.emplace(id, result);
    }
    const Id result = rewritten.at(root);
    if (result == root) last_failure = "no_concatenated_source";
    return result;
  }
};
} // namespace rg
