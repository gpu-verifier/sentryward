#pragma once
#include "core.hpp"
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace rg {
// An exact congruence context for optional local rewrites. When both sides
// are products (or sums) whose operands agree except for the remaining
// factors (addends) of each side, the pair of remainders is the place where
// they differ: if a rewrite proves left' = left and right' = right inside it,
// rebuilding the same shell around them gives equal outputs. Peeling stops
// when the left (reference) remainder is a Fold (Sum or Max) or a Select,
// which the projection stage recognizes itself; the right side is not tested.
// O(depth * arity) per output; no node is visited twice.
class CommonShell {
  struct Layer {
    bool product;
    Q scalar;                                  // product: common scalar
    std::vector<std::pair<Id, Q>> common;      // shared factors or (addend, coefficient)
  };
  std::vector<Layer> layers;
  Id left_root = invalid, right_root = invalid;
  static constexpr size_t max_depth = 8, max_arity = 64;

  // Multiset difference of two operand lists; empty common part is no layer.
  static bool split(const std::vector<std::pair<Id, Q>> &l, const std::vector<std::pair<Id, Q>> &r,
                    std::vector<std::pair<Id, Q>> &common, std::vector<std::pair<Id, Q>> &left,
                    std::vector<std::pair<Id, Q>> &right) {
    auto x = l, y = r;
    std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
    std::set_intersection(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(common));
    std::set_difference(x.begin(), x.end(), common.begin(), common.end(), std::back_inserter(left));
    std::set_difference(y.begin(), y.end(), common.begin(), common.end(), std::back_inserter(right));
    return !common.empty() && !left.empty() && !right.empty();
  }
  static Id build(Arena &a, const Layer &layer, const std::vector<std::pair<Id, Q>> &rest) {
    std::vector<Id> xs;
    if (layer.product) {
      xs.push_back(a.constant(layer.scalar));
      for (const auto &[id, unused] : layer.common) { (void)unused; xs.push_back(id); }
      for (const auto &[id, unused] : rest) { (void)unused; xs.push_back(id); }
      return a.mul(std::move(xs));
    }
    for (const auto *part : {&layer.common, &rest})
      for (const auto &[id, c] : *part) xs.push_back(a.mul({a.constant(c), id}));
    return a.add(std::move(xs));
  }
  Id rebuild(Arena &a, Id inner, Id peeled, Id root) const {
    if (inner == peeled) return root;
    for (size_t i = layers.size(); i-- > 0;) inner = build(a, layers[i], {{inner, Q(1)}});
    return inner;
  }

public:
  Id left = invalid, right = invalid;
  bool peeled() const { return !layers.empty(); }
  static CommonShell of(Arena &a, Id l, Id r) {
    CommonShell s; s.left_root = s.left = l; s.right_root = s.right = r;
    for (size_t depth = 0; depth < max_depth; ++depth) {
      const auto &x = a.nodes[s.left], &y = a.nodes[s.right];
      if (x.op != y.op || (x.op != "mul" && x.op != "add") || !x.facts.finite || !y.facts.finite ||
          x.args.size() > max_arity || y.args.size() > max_arity) break;
      const bool product = x.op == "mul";
      if (product && (x.data.size() != 1 || y.data.size() != 1 || x.data[0] != y.data[0])) break;
      if (!product && (x.data.size() != x.args.size() || y.data.size() != y.args.size())) break;
      std::vector<std::pair<Id, Q>> xl, yl;
      for (size_t i = 0; i < x.args.size(); ++i) xl.emplace_back(x.args[i], product ? Q(1) : x.data[i]);
      for (size_t i = 0; i < y.args.size(); ++i) yl.emplace_back(y.args[i], product ? Q(1) : y.data[i]);
      Layer layer{product, product ? x.data[0] : Q(1), {}};
      std::vector<std::pair<Id, Q>> lrest, rrest;
      if (!split(xl, yl, layer.common, lrest, rrest)) break;
      // The remaining operands of each side form its inner value (a product
      // with a unit scalar, or a sum).
      auto inner = [&](const std::vector<std::pair<Id, Q>> &rest) {
        if (rest.size() == 1 && rest[0].second == 1) return rest[0].first;
        return build(a, Layer{product, Q(1), {}}, rest);
      };
      s.left = inner(lrest); s.right = inner(rrest);
      s.layers.push_back(std::move(layer));
      const auto &op = a.nodes[s.left].op;
      if (op == "fold" || op == "select") break;
    }
    return s;
  }
  Id rebuild_left(Arena &a, Id inner) const { return rebuild(a, inner, left, left_root); }
  Id rebuild_right(Arena &a, Id inner) const { return rebuild(a, inner, right, right_root); }

  // Rule (congruent operands): c * x_1 * ... * x_k * X = c * y_1 * ... * y_k * Y and
  // sum_i c_i x_i + X = sum_i c_i y_i + Y whenever x_i = y_i for every i and X = Y. Both sides
  // are descended together through products (equal scalar) and sums: operands identical on both
  // sides (the multiset intersection, as in the peel above) need no proof; of the others, an
  // operand with exactly one partner of the same operator, tag and (in a sum) coefficient on the
  // other side, and that partner with exactly one such operand, is paired with it and descended
  // (then, among the products left, one pair sharing an identical factor, each the other's only one);
  // the operands left over on both sides form one remainder pair X = Y (a single operand pair with
  // equal coefficients is descended too). A pair that does not descend is an obligation. The
  // values are equal when every obligation is proved; this only proposes the pairs, which the
  // caller proves with its exact provers. A nested shell such as
  // e1 * (S_1 + e2 * (S_2 + e3 * (...))) against the same shell with T_1, T_2, ... gives the
  // obligations S_j = T_j, one per level, instead of one proof over every S_j at once.
  // Each left node is descended at most once (a second, different partner makes that pair an
  // obligation), so the work is O(left nodes descended * arity^3) with arity <= max_arity.
  // Returns false when the pair does not descend at all (the only obligation would be (l, r)).
  static bool congruent_pairs(Arena &a, Id l, Id r, std::vector<std::pair<Id, Id>> &pairs) {
    std::unordered_map<Id, Id> partner;
    std::vector<std::pair<Id, Id>> todo{{l, r}};
    bool descended = false;
    // The arity bound is a route bound of this pairing (an operator above it is one obligation):
    // max_arity in round 1, scaled in later rounds (work_bounds::RouteBound).
    const size_t arity_bound = sentryward::work_bounds::RouteBound(max_arity);
    while (!todo.empty()) {
      auto [x, y] = todo.back(); todo.pop_back();
      a.check();
      if (x == y) continue;
      auto obligation = [&](Id u, Id v) {
        if (std::find(pairs.begin(), pairs.end(), std::pair(u, v)) == pairs.end()) pairs.emplace_back(u, v);
      };
      if (auto it = partner.find(x); it != partner.end()) {
        if (it->second != y) obligation(x, y);
        continue;
      }
      partner.emplace(x, y);
      const auto &m = a.nodes[x], &n = a.nodes[y];
      if (m.op != n.op || (m.op != "mul" && m.op != "add") || !m.facts.finite || !n.facts.finite ||
          m.args.size() > arity_bound || n.args.size() > arity_bound) {
        if (m.op == n.op && (m.op == "mul" || m.op == "add") && m.facts.finite && n.facts.finite) sentryward::work_bounds::Hit();
        obligation(x, y); continue;
      }
      const bool product = m.op == "mul";
      if (product && (m.data.size() != 1 || n.data.size() != 1 || m.data[0] != n.data[0])) { obligation(x, y); continue; }
      if (!product && (m.data.size() != m.args.size() || n.data.size() != n.args.size())) { obligation(x, y); continue; }
      std::vector<std::pair<Id, Q>> xl, yl, common, lrest, rrest;
      for (size_t i = 0; i < m.args.size(); ++i) xl.emplace_back(m.args[i], product ? Q(1) : m.data[i]);
      for (size_t i = 0; i < n.args.size(); ++i) yl.emplace_back(n.args[i], product ? Q(1) : n.data[i]);
      split(xl, yl, common, lrest, rrest);
      if (lrest.empty() || rrest.empty()) { obligation(x, y); continue; }
      const auto same_kind = [&](const std::pair<Id, Q> &p, const std::pair<Id, Q> &q) {
        const auto &u = a.nodes[p.first], &v = a.nodes[q.first];
        return p.second == q.second && u.op == v.op && u.tag == v.tag;
      };
      std::vector<int> match(lrest.size(), -1);
      std::vector<bool> used(rrest.size(), false);
      for (size_t i = 0; i < lrest.size(); ++i) {
        int found = -1, candidates = 0;
        for (size_t j = 0; j < rrest.size(); ++j)
          if (same_kind(lrest[i], rrest[j])) { ++candidates; found = int(j); }
        if (candidates != 1) continue;
        size_t reverse = 0;
        for (size_t k = 0; k < lrest.size(); ++k) reverse += same_kind(lrest[k], rrest[size_t(found)]);
        if (reverse != 1) continue;
        match[i] = found; used[size_t(found)] = true;
      }
      // Products not paired above: a product and a product of the other side with the same
      // coefficient that share an identical factor (a common decay, say), each the other's only
      // such partner.
      std::vector<std::unordered_set<Id>> right_factors(rrest.size());
      for (size_t j = 0; j < rrest.size(); ++j)
        if (const auto &v = a.nodes[rrest[j].first]; v.op == "mul") right_factors[j].insert(v.args.begin(), v.args.end());
      const auto share = [&](size_t i, size_t j) {
        const auto &u = a.nodes[lrest[i].first];
        if (lrest[i].second != rrest[j].second || u.op != "mul") return false;
        for (Id f : u.args) if (right_factors[j].contains(f)) return true;
        return false;
      };
      for (size_t i = 0; i < lrest.size(); ++i) {
        if (match[i] >= 0) continue;
        int found = -1, candidates = 0;
        for (size_t j = 0; j < rrest.size(); ++j)
          if (!used[j] && share(i, j)) { ++candidates; found = int(j); }
        if (candidates != 1) continue;
        size_t reverse = 0;
        for (size_t k = 0; k < lrest.size(); ++k) reverse += match[k] < 0 && share(k, size_t(found));
        if (reverse != 1) continue;
        match[i] = found; used[size_t(found)] = true;
      }
      std::vector<std::pair<Id, Q>> lleft, rleft;
      for (size_t i = 0; i < lrest.size(); ++i) if (match[i] < 0) lleft.push_back(lrest[i]);
      for (size_t j = 0; j < rrest.size(); ++j) if (!used[j]) rleft.push_back(rrest[j]);
      // A remainder on one side only (the other side's operands all paired) is not a pair.
      if (lleft.empty() != rleft.empty()) { obligation(x, y); continue; }
      if (lleft.size() == 1 && rleft.size() == 1 && lleft[0].second == rleft[0].second) {
        match[size_t(std::find(match.begin(), match.end(), -1) - match.begin())] =
            int(std::find(used.begin(), used.end(), false) - used.begin());
        lleft.clear(); rleft.clear();
      }
      descended = true;
      for (size_t i = 0; i < lrest.size(); ++i)
        if (match[i] >= 0) todo.emplace_back(lrest[i].first, rrest[size_t(match[i])].first);
      if (!lleft.empty()) {
        const Layer unit{product, Q(1), {}};
        obligation(build(a, unit, lleft), build(a, unit, rleft));
      }
    }
    return descended;
  }
};
} // namespace rg
