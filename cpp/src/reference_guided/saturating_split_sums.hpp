#pragma once
#include "checker.hpp"
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace rg {

// Rule (saturating split sums). A saturating split of a finite value x keeps
// p_0 = sat(x) = clamp(x, -M, M), then splits the scaled remainder again: r_1 = s (x - p_0), p_1 = clamp(r_1, -M, M),
// r_2 = s (r_1 - p_1), p_2 = clamp(r_2, -M, M), ... (cvt.rn.satfinite.bf16x2.f32 imports as the clamp to +-bf16max;
// the roundings inside the split are identities in the ideal-real model). Telescoping, for n parts,
//   p_0 + p_1 / s + ... + p_{n-1} / s^(n-1) = x - (r_n - p_{n-1}) / s^(n-1),
// which is x exactly when the last part never saturates, i.e. when r_{n-1} provably lies in [-M, M].
// Side condition (Arena::split_remainder_range): for x in [-B, B] (its storage range: a typed input read is a finite
// element of its format), x - p_0 lies in [-(B - M), B - M] and in general r_{i+1} lies in s [-max(0, R_i - M),
// max(0, R_i - M)] for r_i in [-R_i, R_i]. For f32 (B = 2^128 - 2^104), bf16 clamps (M = 2^128 - 2^120) and s = 2^8:
// R_1 = 2^8 (B - M) = 2^128 - 2^112 and R_2 = 2^8 (R_1 - M) = 2^128 - 2^120 = M, so the third part never saturates
// and the three-way split is exact for every finite f32 (with s = 2^7 already the two-way split is). The rule
// refuses whenever the range of the last stage is not established inside its clamp.
//
// The route rewrites the kernel's normalized value. Each node is read as an exact polynomial over atoms (poly):
// sums and products of finite nodes expand, a clamp whose argument provably lies inside it is its argument (the
// side condition above), any other clamp is an atom, with clamp(-y, -M, M) = -clamp(y, -M, M) (a symmetric clamp is
// odd) so that x - p_0 written with clamp(-x) and the part clamp(x) meet; every other node is an atom of its own.
// A sum whose polynomial holds no clamp atom although its terms did (the parts cancel) is replaced by that
// polynomial, rebuilt from its atoms. Sums of Folds are first regrouped where exact: Sum Folds with seed 0 over the
// same binder and count are one Fold of the weighted sum of their bodies (finite sums are linear), and a Fold over
// k m values is k Folds over a binder of m values (v = k u + r, interleaved, or v = u + r m, blocked: a reindexing
// of the same finite set; the substituted values lie in v's domain), tried only when it makes a group of Folds
// clamp-free. So the scaled partial Folds of products of split parts of A and B become the Fold of
// (sum of A's parts)(sum of B's parts) = A B over k. Only for families the base routes left unproved; the gate is
// Arena::split_stage_clamps (no clamp of a sum holding a clamp term: nothing to do, O(1)).
// Cost: one pass over the value's sum/product/Fold shells (at most visit_limit nodes, else no rewrite), one
// polynomial per visited node (memoized; at most poly_limit monomials, else the node is an atom), and per regrouped
// Fold of k m values k substitutions of its body (Checker::substitute_nodes, at most 4096 nodes each).
struct SaturatingSplitSums {
  Checker &checker;
  Arena &arena;
  explicit SaturatingSplitSums(Checker &c) : checker(c), arena(c.arena) {}

  using Key = uint64_t;              // (kind << 32) | id: kind 0 an Arena node, kind 1 a clamp atom
  using Monomial = std::vector<Key>;  // sorted
  using Poly = std::map<Monomial, Q>;
  static constexpr size_t poly_limit = 256, visit_limit = size_t(1) << 16, residue_limit = 64;
  static constexpr unsigned depth_limit = 64;
  std::map<std::tuple<Q, Q, Poly>, uint32_t> atoms;
  std::unordered_map<Id, Poly> polys;
  size_t sum_rewrites = 0, fold_regroups = 0, residue_splits = 0;
  std::string last_failure;

  static bool clamp_atom(Key k) { return (k >> 32) == 1; }
  static bool has_clamp_atom(const Poly &p) {
    for (const auto &[m, c] : p)
      for (Key k : m)
        if (clamp_atom(k)) return true;
    return false;
  }
  static void add_scaled(Poly &out, const Poly &p, const Q &c) {
    for (const auto &[m, k] : p) {
      auto [it, inserted] = out.try_emplace(m, 0);
      it->second += c * k;
      if (it->second == 0) out.erase(it);
    }
  }
  static Poly multiply(const Poly &x, const Poly &y) {
    Poly out;
    for (const auto &[mx, cx] : x)
      for (const auto &[my, cy] : y) {
        Monomial m;
        m.reserve(mx.size() + my.size());
        std::merge(mx.begin(), mx.end(), my.begin(), my.end(), std::back_inserter(m));
        auto [it, inserted] = out.try_emplace(std::move(m), 0);
        it->second += cx * cy;
        if (it->second == 0) out.erase(it);
      }
    return out;
  }
  static Poly leaf(Id x) { return Poly{{Monomial{Key(x)}, Q(1)}}; }

  // The exact polynomial of x over atoms (see above). Memoized per node.
  const Poly &poly(Id x, unsigned depth = 0) {
    if (auto it = polys.find(x); it != polys.end()) return it->second;
    Poly p = compute(x, depth);
    return polys.emplace(x, std::move(p)).first->second;
  }
  Poly compute(Id x, unsigned depth) {
    arena.check();
    const auto &n = arena.nodes[x];
    if (depth >= depth_limit) return leaf(x);
    if (n.op == "const") return n.data[0] == 0 ? Poly{} : Poly{{Monomial{}, n.data[0]}};
    if (n.op == "add" && n.facts.finite && n.args.size() == n.data.size()) {
      Poly out;
      for (size_t j = 0; j < n.args.size(); ++j) {
        add_scaled(out, poly(n.args[j], depth + 1), n.data[j]);
        if (out.size() > poly_limit) return leaf(x);
      }
      return out;
    }
    if (n.op == "mul" && n.facts.finite && n.data.size() == 1 && !n.args.empty()) {
      Poly out{{Monomial{}, n.data[0]}};
      for (Id y : n.args) {
        const Poly &f = poly(y, depth + 1);
        if (out.size() * f.size() > poly_limit) return leaf(x);
        out = multiply(out, f);
      }
      return out;
    }
    if (n.op == "clamp" && n.args.size() == 1 && n.data.size() == 2) {
      const Id y = n.args[0];
      const Q &l = n.data[0], &h = n.data[1];
      // The side condition: the argument provably lies inside the clamp, which is then the identity.
      if (const auto r = arena.split_remainder_range(y); r && r->first >= l && r->second <= h) {
        ++arena.stats["saturating_split_inactive_clamps"];
        return poly(y, depth + 1);
      }
      Poly argument = poly(y, depth + 1);
      Q sign = 1;
      if (l == -h && !argument.empty() && argument.begin()->second < 0) {
        sign = -1;
        for (auto &[m, c] : argument) c = -c;
      }
      const auto [it, inserted] = atoms.try_emplace(std::tuple(l, h, std::move(argument)), uint32_t(atoms.size()));
      return Poly{{Monomial{(Key(1) << 32) | it->second}, sign}};
    }
    return leaf(x);
  }

  // A clamp-free polynomial as an Arena value (its atoms are Arena nodes).
  Id rebuild(const Poly &p) {
    std::vector<Id> terms;
    for (const auto &[m, c] : p) {
      std::vector<Id> factors{arena.constant(c)};
      for (Key k : m) factors.push_back(Id(k));
      terms.push_back(arena.mul(std::move(factors)));
    }
    return arena.add(std::move(terms));
  }

  struct FoldTerm { Id fold, binder, body; Z count; Q c; };
  static std::optional<std::pair<Id, Z>> sum_fold(const Arena &a, Id x) {
    const auto &n = a.nodes[x];
    if (n.op != "fold" || n.tag != "Sum" || n.args.size() != 2 || n.data.size() != 2 || n.args[0] != a.zero ||
        !n.facts.finite || n.data[0].denominator() != 1 || n.data[1].denominator() != 1 || n.data[0] < 0 ||
        n.data[0] >= Q(a.nodes.size()) || n.data[1] < 1)
      return std::nullopt;
    return std::pair(n.data[0].numerator().convert_to<Id>(), n.data[1].numerator());
  }
  // v is a Fold binder over [0, count - 1].
  bool binder_domain(Id v, const Z &count) const {
    const auto &n = arena.nodes[v];
    return n.op == "var" && n.bounds && n.bounds->first == 0 && n.bounds->second == Q(count - 1);
  }

  // A sum's terms regrouped and rewritten where its parts cancel (see above); s itself otherwise.
  Id rewrite_sum(Id s) {
    const auto &n = arena.nodes[s];
    if (n.op != "add" || !n.facts.finite || n.args.size() != n.data.size()) return s;
    const std::vector<Id> args = n.args;
    const std::vector<Q> data = n.data;
    std::vector<FoldTerm> folds;
    std::vector<size_t> fold_index(args.size(), SIZE_MAX);
    bool any = false;
    Poly rest;
    bool rest_atoms = false;
    for (size_t j = 0; j < args.size(); ++j) {
      if (const auto f = sum_fold(arena, args[j])) {
        const Id body = arena.nodes[args[j]].args[1];
        if (has_clamp_atom(poly(body))) {
          fold_index[j] = folds.size();
          folds.push_back({args[j], f->first, body, f->second, data[j]});
          any = true;
        }
        continue;
      }
      const Poly &p = poly(args[j]);
      if (has_clamp_atom(p)) { rest_atoms = true; any = true; }
    }
    if (!any) return s;
    // Groups of Fold terms over one (binder, count), in first-appearance order.
    std::vector<std::pair<std::pair<Id, Z>, std::vector<size_t>>> groups;
    for (size_t t = 0; t < folds.size(); ++t) {
      const auto key = std::pair(folds[t].binder, folds[t].count);
      auto it = std::find_if(groups.begin(), groups.end(), [&](const auto &g) { return g.first == key; });
      if (it == groups.end()) groups.push_back({key, {t}});
      else it->second.push_back(t);
    }
    std::vector<Poly> group_poly(groups.size());
    for (size_t g = 0; g < groups.size(); ++g)
      for (size_t t : groups[g].second) add_scaled(group_poly[g], poly(folds[t].body), folds[t].c);
    // Residue regrouping: a group over k m values joins a group over m values when the union is clamp-free.
    std::vector<size_t> merged_into(groups.size(), SIZE_MAX);
    for (size_t big = 0; big < groups.size(); ++big) {
      if (!has_clamp_atom(group_poly[big])) continue;
      const auto [v, n_big] = groups[big].first;
      if (!binder_domain(v, n_big)) continue;
      for (size_t small = 0; small < groups.size() && merged_into[big] == SIZE_MAX; ++small) {
        const auto [u, m] = groups[small].first;
        if (small == big || merged_into[small] != SIZE_MAX || u == v || m < 1 || n_big % m != 0) continue;
        const Z k = n_big / m;
        if (k < 2 || k > Z(residue_limit) || !binder_domain(u, m) || !has_clamp_atom(group_poly[small])) continue;
        for (const bool interleaved : {true, false}) {
          Poly union_poly = group_poly[small];
          bool ok = true;
          for (size_t t : groups[big].second) {
            for (Z r = 0; r < k && ok; ++r) {
              const Id value = interleaved ? arena.add({arena.mul({arena.constant(Q(k)), u}), arena.constant(Q(r))})
                                           : arena.add({u, arena.constant(Q(r * m))});
              const Id body = checker.substitute_nodes(folds[t].body, {{v, value}});
              if (body == invalid || arena.depends(body, v)) { ok = false; break; }
              add_scaled(union_poly, poly(body), folds[t].c);
            }
            if (!ok) break;
          }
          if (ok && !has_clamp_atom(union_poly)) {
            group_poly[small] = std::move(union_poly);
            merged_into[big] = small;
            ++residue_splits;
            ++arena.stats["saturating_split_residue_regroups"];
            break;
          }
        }
      }
    }
    // Rebuild: untouched terms, one Fold per clamp-free group, the clamp-free rest.
    std::vector<bool> consumed(args.size(), false);
    std::vector<Id> out;
    bool changed = false;
    for (size_t g = 0; g < groups.size(); ++g) {
      if (merged_into[g] != SIZE_MAX || has_clamp_atom(group_poly[g])) continue;
      const Id body = rebuild(group_poly[g]);
      const Id fold = checker.reapply(folds[groups[g].second.front()].fold, {arena.zero, body});
      out.push_back(fold);
      for (size_t t : groups[g].second) consumed[std::find(args.begin(), args.end(), folds[t].fold) - args.begin()] = true;
      for (size_t big = 0; big < groups.size(); ++big)
        if (merged_into[big] == g)
          for (size_t t : groups[big].second)
            consumed[std::find(args.begin(), args.end(), folds[t].fold) - args.begin()] = true;
      ++fold_regroups;
      ++arena.stats["saturating_split_fold_regroups"];
      changed = true;
    }
    if (rest_atoms) {
      Poly p;
      for (size_t j = 0; j < args.size(); ++j)
        if (!sum_fold(arena, args[j])) add_scaled(p, poly(args[j]), data[j]);
      if (!has_clamp_atom(p)) {
        out.push_back(rebuild(p));
        for (size_t j = 0; j < args.size(); ++j)
          if (!sum_fold(arena, args[j])) consumed[j] = true;
        changed = true;
      }
    }
    if (!changed) return s;
    for (size_t j = 0; j < args.size(); ++j)
      if (!consumed[j]) out.push_back(arena.mul({arena.constant(data[j]), args[j]}));
    ++sum_rewrites;
    ++arena.stats["saturating_split_sum_rewrites"];
    return arena.add(std::move(out));
  }

  // The value with every sum on its sum/product/Fold shells rewritten (post-order); root itself when nothing applies.
  Id rewrite(Id root) {
    if (!arena.split_stage_clamps) return root;
    std::unordered_map<Id, Id> memo;
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    size_t visits = 0;
    const auto shell = [&](const Node &n) { return n.op == "fold" || n.op == "add" || n.op == "mul"; };
    while (!todo.empty()) {
      arena.check();
      auto [id, ready] = todo.back();
      todo.pop_back();
      if (memo.contains(id)) continue;
      const auto &n = arena.nodes[id];
      if (!shell(n)) { memo.emplace(id, id); continue; }
      if (!ready) {
        if (++visits > visit_limit) { last_failure = "visit_limit"; return root; }
        todo.emplace_back(id, true);
        for (Id y : n.args) if (!memo.contains(y)) todo.emplace_back(y, false);
        continue;
      }
      std::vector<Id> args;
      bool changed = false;
      for (Id y : n.args) { args.push_back(memo.at(y)); changed = changed || args.back() != y; }
      Id out = changed ? checker.reapply(id, args) : id;
      if (arena.nodes[out].op == "add") out = rewrite_sum(out);
      memo.emplace(id, out);
    }
    return memo.at(root);
  }
};

} // namespace rg
