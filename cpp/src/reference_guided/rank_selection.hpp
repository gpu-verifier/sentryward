#pragma once
#include "checker.hpp"
#include <bit>

namespace rg {

// Rule (rank selection): a reference that selects by pairwise ranks,
//   N_K = sum_b [R(b) = K] f(b),   R(b) = sum_b' P(b', b),
//   P(b', b) = [V(b') > V(b)] or ([V(b') = V(b)] and [b' < b])   (stable descending order, lowest index first),
// against a kernel that selects the K-th largest of packed keys W_e = c_e + 2^s H_e with H_e = enc(floatbits(v_e))
// the order-preserving encoding of v_e and distinct low fields c_e < 2^s (e.g. top-k routing words
// (key << 32) | (expert ^ 65535), sorted per lane by a comparator network and merged across a warp by
// repeated maxima that pop the winning lane's head).
//
// Kernel side (order statistics). For keys of one universe U (pairwise distinct: distinct c_e), a value is
// classified as OS(S, r, i): the i-th largest (0-based) of S \ Top_r(U), where Top_r(U) are the r largest keys of
// U and S is a subset of U.
//  - a key is OS({e}, 0, 0); max / min networks over at most table_limit keys are classified by the 0-1 principle:
//    a composition of max and min (min is the Arena's -max(-x, ..)) commutes with every monotone map, so it equals
//    the j-th largest of its keys for all inputs exactly when it does for all 0/1 inputs (its truth table is the
//    threshold function "at least j + 1 ones"); exact, no distinctness needed;
//  - max(OS(S_1, r, 0), ..., OS(S_m, r, 0)) with pairwise disjoint S_j is OS(S_1 u ... u S_m, r, 0);
//  - (pop) select(T = h, y, z) with T = OS(U, r, 0) (the largest key not yet taken), h = OS(S, r, 0),
//    y = OS(S, r, i + 1), z = OS(S, r, i) is OS(S, r + 1, i): if T is in S it is S's largest remaining key, so
//    h = T and the list shifts; otherwise h is another key, h != T (distinct keys), and S \ Top_(r+1) = S \ Top_r;
//  - a 64-bit value rebuilt from its two 32-bit halves, lo + 2^32 hi, where both halves are the same selections of
//    the halves of keys (a shuffle of a selected word), is that selection (every key is below 2^64).
//  OS(U, r, i) is the (r + i)-th largest key of U. Every class requires |S| >= r + i + 1 (the key exists).
// Keys and reference. The kernel's order W_e > W_e' is v_e > v_e', or v_e = v_e' and c_e > c_e' (enc is strictly
// increasing on non-NaN values, +0 = -0 as in every max/argmax rule). Each key's v_e is
// matched to the reference instance V(d) of the same Arena node (the inputs read at the same coordinates), and
// c_e must decrease as d increases, so the kernel order is the reference's stable descending order and the key of
// rank K is the one whose index d has R(d) = K: the kernel's selection (a key-low-bits index function, or a
// select tree over it) at that key equals f(d) for every key, checked key by key.
// Proof assembly: every maximal kernel subexpression that depends on one selected key T_K (and on no other) is
// replaced by one atom, and so is every reference N_K proved equal to it (a Sum fold over a small outer index whose
// body is N_K(k') is unrolled first); the two rewritten values are then compared by the exact normal form.
// Only after every other route left the family unproved (monotone). Cost: O(kernel nodes) classification with
// truth tables of at most 2^table_limit bits; O(keys x (template nodes + select depth)) per selection.
class RankSelection {
public:
  explicit RankSelection(Checker &owner) : checker(owner), arena(owner.arena) {}
  std::string last_failure;
  J receipt;

  std::optional<J> prove(Id reference_value, Id kernel_normal) {
    try {
      return prove_unchecked(reference_value, kernel_normal);
    } catch (const Unsupported &e) {
      last_failure = std::string("unsupported: ") + e.what();
      return std::nullopt;
    }
  }

  // The comparison's route (one hook line in comparison.cpp): only for families every route before it left
  // unproved. Records the proof or the decline in the family's row. Exact.
  static bool route(Checker &checker, Id reference_value, Id kernel_normal, J &row) {
    const auto start = std::chrono::steady_clock::now();
    RankSelection ranks(checker);
    const auto proof = ranks.prove(reference_value, kernel_normal);
    if (proof) row["rank_selection_proof"] = *proof;
    else if (!ranks.last_failure.empty()) {
      row["rank_selection_decline"] = ranks.last_failure;
      if (!ranks.receipt.empty()) row["rank_selection_decline_detail"] = ranks.receipt;
    }
    row["rank_selection_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    // A failed attempt may have normalized rewritten reference values: the reduction vocabulary is the family's again.
    if (!proof && ranks.normalized_reference) {
      try { checker.normalize(reference_value, true); } catch (const Unsupported &) { ++checker.arena.stats["rank_selection_restore_declines"]; }
    }
    return bool(proof);
  }

  static constexpr unsigned table_limit = 12;     // keys of a truth-table (0-1 principle) class
  static constexpr size_t root_limit = 64;        // selected keys per family
  static constexpr size_t unroll_limit = 64;      // outer Sum extent unrolled around a rank sum
  static constexpr size_t key_limit = 1u << 16;   // keys per universe
  static constexpr size_t select_depth_limit = 256;

private:
  Checker &checker;
  Arena &arena;
  bool normalized_reference = false;

  // ---- keys -------------------------------------------------------------------------------------------------
  struct Key { Id high; Q low; unsigned shift; };  // W = low + 2^shift * high
  std::vector<Key> keys;
  std::map<std::tuple<Id, Q, unsigned>, uint32_t> key_index;

  // A key W = c + 2^s H (an Arena add of the constant c, 0 <= c < 2^s, and 2^s times an integer H >= 0 below
  // 2^(64 - s); for c = 0 the product 2^s H alone), or its negation -W (the Arena's min form): the key's index
  // and sign.
  std::optional<std::pair<uint32_t, int>> key_of(Id x) {
    const auto &n = arena.nodes[x];
    Id h;
    Q c, k;
    if (n.op == "mul" && n.args.size() == 1 && n.data.size() == 1) {
      h = n.args[0]; c = 0; k = n.data[0];
    } else {
      if (n.op != "add" || n.args.size() != 2 || n.data.size() != 2) return std::nullopt;
      const size_t at = n.args[0] == arena.one ? 0 : n.args[1] == arena.one ? 1 : 2;
      if (at == 2) return std::nullopt;
      h = n.args[1 - at]; c = n.data[at]; k = n.data[1 - at];
    }
    int sign = 1;
    if (k < 0) { sign = -1; c = -c; k = -k; }
    if (k.denominator() != 1 || c.denominator() != 1) return std::nullopt;
    const Z kz = k.numerator();
    if (kz < 2 || (kz & (kz - 1)) != 0) return std::nullopt;
    const unsigned s = boost::multiprecision::msb(kz);
    if (s > 63 || c < 0 || c >= Q(kz)) return std::nullopt;
    const auto &hb = arena.nodes[h].bounds;
    if (!arena.nodes[h].facts.finite || !hb || hb->first < 0 || hb->second >= Q(pow2(64 - s)) || !arena.known_bits(h).integer)
      return std::nullopt;
    auto [it, fresh] = key_index.emplace(std::tuple(h, c, s), uint32_t(keys.size()));
    if (fresh) {
      if (keys.size() >= key_limit) return std::nullopt;
      keys.push_back({h, c, s});
    }
    return std::pair(it->second, sign);
  }

  // ---- key sets ---------------------------------------------------------------------------------------------
  std::vector<std::vector<uint32_t>> sets;        // sorted key indices
  std::map<std::vector<uint32_t>, uint32_t> set_index;
  uint32_t set_of(std::vector<uint32_t> s) {
    std::sort(s.begin(), s.end());
    auto [it, fresh] = set_index.emplace(s, uint32_t(sets.size()));
    if (fresh) sets.push_back(std::move(s));
    return it->second;
  }

  // ---- classes ----------------------------------------------------------------------------------------------
  static constexpr uint32_t no_universe = UINT32_MAX;
  struct Class {
    int sign = 1;                                 // value = sign * g
    uint32_t set = 0;                             // keys g depends on
    std::vector<uint64_t> table;                  // g's truth table (0-1 principle), when |set| <= table_limit
    bool os = false;                              // g = OS(set, r, i) (sign 1)
    uint32_t universe = no_universe;              // U for r >= 1
    unsigned r = 0, i = 0;
  };
  std::unordered_map<Id, std::optional<Class>> classes;

  static bool bit(const std::vector<uint64_t> &t, size_t x) { return (t[x >> 6] >> (x & 63)) & 1; }
  static void set_bit(std::vector<uint64_t> &t, size_t x) { t[x >> 6] |= uint64_t(1) << (x & 63); }

  // The threshold function "at least j + 1 of the m keys": the j-th largest. Returns j or nothing.
  static std::optional<unsigned> threshold_rank(const std::vector<uint64_t> &t, unsigned m) {
    for (unsigned j = 0; j < m; ++j) {
      bool all = true;
      for (size_t x = 0; x < (size_t(1) << m) && all; ++x)
        all = bit(t, x) == (unsigned(std::popcount(uint64_t(x))) >= j + 1);
      if (all) return j;
    }
    return std::nullopt;
  }
  void mark_os(Class &c) {
    if (c.sign != 1 || c.table.empty()) return;
    if (auto j = threshold_rank(c.table, unsigned(sets[c.set].size()))) {
      c.os = true; c.universe = no_universe; c.r = 0; c.i = *j;
    }
  }
  // g's table lifted to the key list `onto` (a superset of g's keys).
  std::vector<uint64_t> lift(const Class &c, const std::vector<uint32_t> &onto) {
    const auto &from = sets[c.set];
    std::vector<unsigned> position;
    for (uint32_t k : from) position.push_back(unsigned(std::lower_bound(onto.begin(), onto.end(), k) - onto.begin()));
    const size_t n = size_t(1) << onto.size();
    std::vector<uint64_t> t((n + 63) / 64, 0);
    for (size_t x = 0; x < n; ++x) {
      size_t y = 0;
      for (size_t j = 0; j < position.size(); ++j) if ((x >> position[j]) & 1) y |= size_t(1) << j;
      if (bit(c.table, y)) set_bit(t, x);
    }
    return t;
  }

  std::optional<Class> classify(Id x, unsigned depth = 0) {
    if (auto it = classes.find(x); it != classes.end()) return it->second;
    arena.check();
    std::optional<Class> out;
    if (depth < 4096) out = classify_uncached(x, depth);
    classes.emplace(x, out);
    return out;
  }

  std::optional<Class> leaf_class(uint32_t key, int sign) {
    Class c; c.sign = sign; c.set = set_of({key}); c.table = {2};
    mark_os(c);
    return c;
  }

  std::optional<Class> classify_uncached(Id x, unsigned depth) {
    const auto &n = arena.nodes[x];
    if (auto k = key_of(x)) return leaf_class(k->first, k->second);
    if (n.op == "mul" && n.args.size() == 1 && n.data.size() == 1 && n.data[0] == -1) {
      auto c = classify(n.args[0], depth + 1);
      if (!c) return std::nullopt;
      c->sign = -c->sign;
      c->os = false;
      mark_os(*c);
      return c;
    }
    if (n.op == "max" && n.args.size() >= 2) return classify_max(n.args, depth);
    if (n.op == "select" && n.args.size() == 3) return classify_pop(n.args[0], n.args[1], n.args[2], depth);
    if (n.op == "add") return classify_halves(x, depth);
    return std::nullopt;
  }

  std::optional<Class> classify_max(const std::vector<Id> &args, unsigned depth) {
    std::vector<Class> cs;
    for (Id y : args) {
      auto c = classify(y, depth + 1);
      if (!c) return std::nullopt;
      cs.push_back(std::move(*c));
    }
    const int sign = cs[0].sign;
    std::vector<uint32_t> all;
    for (const auto &c : cs) {
      if (c.sign != sign) return std::nullopt;
      all.insert(all.end(), sets[c.set].begin(), sets[c.set].end());
    }
    std::sort(all.begin(), all.end());
    const bool disjoint = std::adjacent_find(all.begin(), all.end()) == all.end();
    all.erase(std::unique(all.begin(), all.end()), all.end());
    const bool tables = std::all_of(cs.begin(), cs.end(), [](const Class &c) { return !c.table.empty(); });
    Class out; out.sign = sign; out.set = set_of(all);
    if (tables && all.size() <= table_limit) {
      // 0-1 principle: max of the lattice polynomials is their OR, -max(-g, ..) = min is their AND.
      out.table.assign(((size_t(1) << all.size()) + 63) / 64, sign > 0 ? 0 : ~uint64_t(0));
      for (const auto &c : cs) {
        const auto t = lift(c, all);
        for (size_t w = 0; w < t.size(); ++w) out.table[w] = sign > 0 ? (out.table[w] | t[w]) : (out.table[w] & t[w]);
      }
      if (all.size() < 6) out.table[0] &= (uint64_t(1) << (size_t(1) << all.size())) - 1;
      mark_os(out);
      return out;  // a lattice polynomial of its keys (an order statistic when its table is a threshold)
    }
    // Disjoint union of the largest remaining keys of each operand.
    if (sign < 0 || !disjoint) return std::nullopt;
    const Class &first = cs[0];
    for (const auto &c : cs)
      if (!c.os || c.i != 0 || c.r != first.r || c.universe != first.universe) return std::nullopt;
    out.table.clear();
    out.os = true; out.r = first.r; out.i = 0; out.universe = first.universe;
    return out;
  }

  // The two operands of an equality test p (T == h, as compare eq(T, h) or compare eq(T - h, 0)).
  std::optional<std::pair<Id, Id>> equality_operands(Id p) {
    const auto &c = arena.nodes[p];
    if (c.op != "compare" || c.tag != "eq" || c.args.size() != 2 || !c.data.empty()) return std::nullopt;
    const auto zero = arena.value(c.args[1]);
    if (zero && *zero == 0) {
      const auto &d = arena.nodes[c.args[0]];
      if (d.op == "add" && d.args.size() == 2 && d.data.size() == 2 &&
          ((d.data[0] == 1 && d.data[1] == -1) || (d.data[0] == -1 && d.data[1] == 1)))
        return std::pair(d.args[0], d.args[1]);
      return std::nullopt;
    }
    return std::pair(c.args[0], c.args[1]);
  }

  // Pop: select(T == h, y, z) -> OS(S, r + 1, i).
  std::optional<Class> pop(Id p, const Class &yes, const Class &no, unsigned depth) {
    const auto operands = equality_operands(p);
    if (!operands) return std::nullopt;
    for (unsigned side = 0; side != 2; ++side) {
      const Id t = side ? operands->second : operands->first, h = side ? operands->first : operands->second;
      const auto ct = classify(t, depth + 1), ch = classify(h, depth + 1);
      if (!ct || !ch || !ct->os || !ch->os || ct->i != 0 || ch->i != 0 || ct->r != ch->r) continue;
      const unsigned r = ct->r;
      // T's set is the universe: for r >= 1 the universe it was classified with.
      if (r > 0 && ct->universe != ct->set) continue;
      const uint32_t universe = ct->set;
      if (r > 0 && ch->universe != universe) continue;
      const auto &u = sets[universe], &s = sets[ch->set];
      if (!std::includes(u.begin(), u.end(), s.begin(), s.end())) continue;
      if (!yes.os || !no.os || yes.set != ch->set || no.set != ch->set || yes.r != r || no.r != r ||
          yes.i != no.i + 1 || (r > 0 && (yes.universe != universe || no.universe != universe)))
        continue;
      if (s.size() < r + no.i + 2) continue;
      Class out; out.sign = 1; out.set = ch->set; out.os = true; out.universe = universe; out.r = r + 1; out.i = no.i;
      ++arena.stats["rank_selection_pops"];
      return out;
    }
    return std::nullopt;
  }

  std::optional<Class> classify_pop(Id p, Id y, Id z, unsigned depth) {
    const auto cy = classify(y, depth + 1), cz = classify(z, depth + 1);
    if (!cy || !cz) return std::nullopt;
    return pop(p, *cy, *cz, depth);
  }

  // A half view of a 64-bit value: extractbits(v, 0 or 32, 32), or a select of half views of the same half.
  // Returns a canonical description (pairs of condition and arms flattened in preorder) for comparing the two
  // halves, and classifies the selected value.
  bool half_shape(Id h, unsigned low, std::vector<Id> &shape, unsigned depth) {
    if (depth > select_depth_limit) return false;
    const auto &n = arena.nodes[h];
    if (n.op == "extractbits" && n.args.size() == 1 && n.data.size() == 2 && n.data[0] == Q(low) && n.data[1] == 32) {
      shape.push_back(n.args[0]);
      return true;
    }
    if (n.op == "select" && n.args.size() == 3) {
      shape.push_back(invalid);
      shape.push_back(n.args[0]);
      return half_shape(n.args[1], low, shape, depth + 1) && half_shape(n.args[2], low, shape, depth + 1);
    }
    return false;
  }
  std::optional<Class> shape_class(const std::vector<Id> &shape, size_t &at, unsigned depth) {
    if (at >= shape.size()) return std::nullopt;
    if (shape[at] != invalid) return classify(shape[at++], depth + 1);
    const Id p = shape[at + 1];
    at += 2;
    const auto yes = shape_class(shape, at, depth + 1);
    if (!yes) return std::nullopt;
    const auto no = shape_class(shape, at, depth + 1);
    if (!no) return std::nullopt;
    return pop(p, *yes, *no, depth);
  }
  std::optional<Class> classify_halves(Id x, unsigned depth) {
    const auto &n = arena.nodes[x];
    if (n.args.size() != 2 || n.data.size() != 2) return std::nullopt;
    const Q word = Q(pow2(32));
    const size_t hi = n.data[0] == word && n.data[1] == 1 ? 0 : n.data[1] == word && n.data[0] == 1 ? 1 : 2;
    if (hi == 2) return std::nullopt;
    std::vector<Id> low_shape, high_shape;
    if (!half_shape(n.args[1 - hi], 0, low_shape, 0) || !half_shape(n.args[hi], 32, high_shape, 0) ||
        low_shape != high_shape)
      return std::nullopt;
    size_t at = 0;
    auto c = shape_class(low_shape, at, depth);
    if (!c || !c->os || at != low_shape.size()) return std::nullopt;
    ++arena.stats["rank_selection_rebuilt_words"];
    return c;
  }

  // ---- the order-preserving encoding of a key's high field ---------------------------------------------------
  // H = enc(floatbits_32(v)) (possibly as word_32 of it): xor(F, M) with M = select(P, 2^31, 2^32 - 1) where P
  // holds exactly when F's sign bit is clear (P a comparison of F or signed(F, 32) with a constant at the sign
  // boundary), or the arms swapped with P's complement. enc(F) = F xor 2^31 for a clear sign bit, F xor (2^32 - 1)
  // = ~F for a set one: strictly increasing from the IEEE order of non-NaN encodings (-0 below +0) to the unsigned
  // order. Returns v; v must be finite or an infinity (no NaN).
  std::optional<Id> encoded_value(Id h) {
    const auto &w = arena.nodes[h];
    if (w.op == "word" && w.args.size() == 1 && w.data.size() == 1 && w.data[0] == 32) return encoded_value(w.args[0]);
    if (w.op != "xor" || w.args.size() != 2) return std::nullopt;
    for (unsigned side = 0; side != 2; ++side) {
      const Id bits = w.args[side], mask = w.args[1 - side];
      const auto &f = arena.nodes[bits];
      if (f.op != "floatbits" || f.args.size() != 1 || f.tag != "f32" || f.data.size() != 1 || f.data[0] != 32) continue;
      const auto &m = arena.nodes[mask];
      if (m.op != "select" || m.args.size() != 3) continue;
      const auto yes = arena.value(m.args[1]), no = arena.value(m.args[2]);
      if (!yes || !no) continue;
      const auto clear = sign_clear_test(m.args[0], bits);
      if (!clear) continue;
      const Q when_clear = *clear ? *yes : *no, when_set = *clear ? *no : *yes;
      if (when_clear != Q(pow2(31)) || when_set != Q(pow2(32) - 1)) continue;
      const Id v = f.args[0];
      if (!arena.nodes[v].facts.finite && arena.nodes[v].op != "infinity") return std::nullopt;
      return v;
    }
    return std::nullopt;
  }
  // Whether p holds exactly when the sign bit of F (bits) is clear (true) or exactly when it is set (false).
  std::optional<bool> sign_clear_test(Id p, Id bits) {
    const auto &c = arena.nodes[p];
    if (c.op != "compare" || c.args.size() != 2 || !c.data.empty()) return std::nullopt;
    for (unsigned side = 0; side != 2; ++side) {
      const Id tested = c.args[side];
      const auto k = arena.value(c.args[1 - side]);
      if (!k || k->denominator() != 1) continue;
      const std::string op = side == 0 ? c.tag : Arena::reverse_comparison(c.tag);
      const auto &t = arena.nodes[tested];
      // threshold at 0 of the signed reading, or at 2^31 of the unsigned one: clear <=> x >= z (x > z - 1).
      // The sign bit itself: extractbits(F, 31, 1) == 0 (clear) / == 1 (set), != likewise.
      if (t.op == "extractbits" && t.args.size() == 1 && t.args[0] == bits && t.data.size() == 2 && t.data[0] == 31 &&
          t.data[1] == 1 && (*k == 0 || *k == 1)) {
        if (op == "eq") return *k == 0;
        if (op == "ne") return *k == 1;
        continue;
      }
      Q z;
      if (t.op == "signed" && t.args.size() == 1 && t.data.size() == 1 && t.data[0] == 32 && t.args[0] == bits) z = 0;
      else if (tested == bits) z = Q(pow2(31));
      else continue;
      if ((op == "ge" && *k == z) || (op == "gt" && *k == z - 1)) return true;
      if ((op == "lt" && *k == z) || (op == "le" && *k == z - 1)) return false;
    }
    return std::nullopt;
  }

  // ---- the selected key's consumers --------------------------------------------------------------------------
  // The value of x when the selected key T is the key e: x may read T only through its low fields
  // extractbits(T, lo, w), lo + w <= shift (the bits of c_e). Integer arithmetic, words, comparisons, selections.
  std::optional<Q> evaluate(Id x, Id t, const Key &key, std::unordered_map<Id, std::optional<Q>> &memo, unsigned depth) {
    if (auto v = arena.value(x)) return v;
    if (auto it = memo.find(x); it != memo.end()) return it->second;
    if (depth > select_depth_limit) return std::nullopt;
    const auto &n = arena.nodes[x];
    std::optional<Q> out;
    const auto arg = [&](size_t j) { return evaluate(n.args[j], t, key, memo, depth + 1); };
    if (n.op == "extractbits" && n.args.size() == 1 && n.data.size() == 2 && n.args[0] == t) {
      const Z lo = n.data[0].numerator(), width = n.data[1].numerator();
      if (lo + width <= Z(key.shift) && key.low.denominator() == 1)
        out = Q(modz(floorz(key.low.numerator(), pow2(lo.convert_to<unsigned>())), pow2(width.convert_to<unsigned>())));
    } else if (n.op == "add" && n.args.size() == n.data.size()) {
      Q s = 0; bool ok = true;
      for (size_t j = 0; j < n.args.size() && ok; ++j) { auto v = arg(j); ok = bool(v); if (ok) s += n.data[j] * *v; }
      if (ok) out = s;
    } else if (n.op == "mul" && n.data.size() == 1) {
      Q s = n.data[0]; bool ok = true;
      for (size_t j = 0; j < n.args.size() && ok; ++j) { auto v = arg(j); ok = bool(v); if (ok) s *= *v; }
      if (ok) out = s;
    } else if ((n.op == "imod" || n.op == "idiv") && n.args.size() == 1 && n.data.size() == 1 && n.data[0].denominator() == 1 && n.data[0] > 0) {
      if (auto v = arg(0); v && v->denominator() == 1)
        out = n.op == "imod" ? Q(modz(v->numerator(), n.data[0].numerator())) : Q(floorz(v->numerator(), n.data[0].numerator()));
    } else if (n.op == "word" && n.args.size() == 1 && n.data.size() == 1) {
      if (auto v = arg(0); v && v->denominator() == 1)
        out = Q(modz(v->numerator(), pow2(n.data[0].numerator().convert_to<unsigned>())));
    } else if (n.op == "compare" && n.args.size() == 2 && n.data.empty()) {
      auto l = arg(0), r = arg(1);
      if (l && r) {
        const auto &g = n.tag;
        out = Q((g == "lt" && *l < *r) || (g == "le" && *l <= *r) || (g == "eq" && *l == *r) || (g == "ne" && *l != *r) ||
                (g == "gt" && *l > *r) || (g == "ge" && *l >= *r) ? 1 : 0);
        if (g != "lt" && g != "le" && g != "eq" && g != "ne" && g != "gt" && g != "ge") out.reset();
      }
    } else if (n.op == "select" && n.args.size() == 3) {
      if (auto c = arg(0)) out = *c != 0 ? arg(1) : arg(2);
    }
    memo.emplace(x, out);
    return out;
  }
  // E at the key e: selections whose conditions are decided by T's low fields are followed to the arm taken; the
  // first node that does not contain T is the value (a constant when E is an index function of T).
  std::optional<Id> value_at(Id e, Id t, const Key &key, const std::unordered_map<Id, uint64_t> &mask, uint64_t bit) {
    Id x = e;
    for (size_t step = 0; step <= select_depth_limit; ++step) {
      const auto it = mask.find(x);
      if (it == mask.end() || !(it->second & bit)) return x;
      std::unordered_map<Id, std::optional<Q>> memo;
      if (auto v = evaluate(x, t, key, memo, 0)) return arena.constant(*v);
      const auto &n = arena.nodes[x];
      if (n.op != "select" || n.args.size() != 3) return std::nullopt;
      memo.clear();
      const auto c = evaluate(n.args[0], t, key, memo, 0);
      if (!c) return std::nullopt;
      x = *c != 0 ? n.args[1] : n.args[2];
    }
    return std::nullopt;
  }

  // ---- reference rank sums -----------------------------------------------------------------------------------
  struct RankSum {
    Id node = invalid, binder = invalid, inner = invalid, payload = invalid, order = invalid, order_inner = invalid;
    Id selector = invalid;   // K (an expression of outer binders and constants)
    size_t count = 0;
  };
  std::unordered_map<Id, std::optional<RankSum>> rank_sums;

  Id substitute(Id root, Id var, Id value, std::unordered_map<Id, Id> &memo) {
    if (!arena.depends(root, var)) return root;
    if (auto it = memo.find(root); it != memo.end()) return it->second;
    arena.check();
    const auto &n = arena.nodes[root];
    Id out;
    if (root == var) out = value;
    else if (n.op == "fold" && !n.data.empty() && n.data[0] == Q(Z(var))) out = root;
    else {
      std::vector<Id> args;
      args.reserve(n.args.size());
      const auto original = n.args;
      for (Id y : original) args.push_back(substitute(y, var, value, memo));
      out = args == original ? root : checker.reapply(root, args);
    }
    memo.emplace(root, out);
    return out;
  }

  // Integer affine form over the two binders: x = alpha * b + beta * b' + gamma.
  std::optional<std::array<Q, 3>> affine(Id x, Id b, Id bp) {
    if (auto v = arena.value(x)) return std::array<Q, 3>{0, 0, *v};
    if (x == b) return std::array<Q, 3>{1, 0, 0};
    if (x == bp) return std::array<Q, 3>{0, 1, 0};
    const auto &n = arena.nodes[x];
    if (n.op == "add" && n.args.size() == n.data.size()) {
      std::array<Q, 3> s{0, 0, 0};
      for (size_t j = 0; j < n.args.size(); ++j) {
        const auto t = affine(n.args[j], b, bp);
        if (!t) return std::nullopt;
        for (int k = 0; k < 3; ++k) s[k] += n.data[j] * (*t)[k];
      }
      return s;
    }
    if (n.op == "mul" && n.args.size() == 1 && n.data.size() == 1) {
      auto t = affine(n.args[0], b, bp);
      if (!t) return std::nullopt;
      for (auto &q : *t) q *= n.data[0];
      return t;
    }
    return std::nullopt;
  }

  // P(b', b) under a case: rel_value = sign(V(b') - V(b)), rel_index = sign(b' - b). 0/1 or nothing.
  std::optional<Q> predicate_at(Id x, Id b, Id bp, Id vb, Id vbp, int rel_value, int rel_index,
                                std::unordered_map<Id, std::optional<Q>> &memo, unsigned depth) {
    if (auto v = arena.value(x)) return v;
    if (auto it = memo.find(x); it != memo.end()) return it->second;
    if (depth > select_depth_limit) return std::nullopt;
    const auto &n = arena.nodes[x];
    std::optional<Q> out;
    const auto arg = [&](size_t j) { return predicate_at(n.args[j], b, bp, vb, vbp, rel_value, rel_index, memo, depth + 1); };
    const auto decide = [](const std::string &g, int sign) -> std::optional<Q> {  // (d op 0) with sign(d) known
      if (g == "lt") return Q(sign < 0); if (g == "le") return Q(sign <= 0); if (g == "eq") return Q(sign == 0);
      if (g == "ne") return Q(sign != 0); if (g == "gt") return Q(sign > 0); if (g == "ge") return Q(sign >= 0);
      return std::nullopt;
    };
    if (n.op == "compare" && n.args.size() == 2 && n.data.empty()) {
      const Id l = n.args[0], r = n.args[1];
      if ((l == vbp && r == vb) || (l == vb && r == vbp)) {
        out = decide(n.tag, l == vbp ? rel_value : -rel_value);
      } else if (auto dl = affine(l, b, bp), dr = affine(r, b, bp); dl && dr) {
        // (l - r) = alpha (b - b') + gamma with integer alpha, gamma; b - b' = -rel_index * m, m >= 1 (or 0).
        const Q alpha = (*dl)[0] - (*dr)[0], beta = (*dl)[1] - (*dr)[1], gamma = (*dl)[2] - (*dr)[2];
        if (alpha + beta == 0 && alpha.denominator() == 1 && gamma.denominator() == 1) {
          if (rel_index == 0) out = decide(n.tag, gamma > 0 ? 1 : gamma < 0 ? -1 : 0);
          else {
            // d = b - b' ranges over [1, inf) (rel_index < 0) or (-inf, -1]: linear, so decided when its value at
            // |d| = 1 and its sign at infinity give the same truth.
            const Q at_one = alpha * Q(-rel_index) + gamma;
            const int far = alpha == 0 ? (gamma > 0 ? 1 : gamma < 0 ? -1 : 0) : ((alpha > 0) == (rel_index < 0) ? 1 : -1);
            const auto first = decide(n.tag, at_one > 0 ? 1 : at_one < 0 ? -1 : 0), last = decide(n.tag, far);
            if (first && last && *first == *last) out = first;
          }
        }
      }
    } else if (n.op == "select" && n.args.size() == 3) {
      if (auto c = arg(0)) out = *c != 0 ? arg(1) : arg(2);
    } else if (n.op == "add" && n.args.size() == n.data.size()) {
      Q s = 0; bool ok = true;
      for (size_t j = 0; j < n.args.size() && ok; ++j) { auto v = arg(j); ok = bool(v); if (ok) s += n.data[j] * *v; }
      if (ok) out = s;
    } else if (n.op == "mul" && n.data.size() == 1) {
      Q s = n.data[0]; bool ok = true;
      for (size_t j = 0; j < n.args.size() && ok; ++j) { auto v = arg(j); ok = bool(v); if (ok) s *= *v; }
      if (ok) out = s;
    }
    memo.emplace(x, out);
    return out;
  }

  // The pair (V(b'), V(b)) the predicate's value comparisons use: every compare whose operands are not affine in
  // the binders compares the same two nodes, one depending only on b', the other only on b.
  std::optional<std::pair<Id, Id>> order_pair(Id p, Id b, Id bp) {
    std::optional<std::pair<Id, Id>> pair;
    std::vector<Id> todo{p};
    std::unordered_set<Id> seen;
    while (!todo.empty()) {
      const Id x = todo.back(); todo.pop_back();
      if (!seen.insert(x).second || seen.size() > 4096) { if (seen.size() > 4096) return std::nullopt; continue; }
      const auto &n = arena.nodes[x];
      if (n.op == "compare" && n.args.size() == 2 && !(affine(n.args[0], b, bp) && affine(n.args[1], b, bp))) {
        Id l = n.args[0], r = n.args[1];
        const bool lp = arena.depends(l, bp) && !arena.depends(l, b), lb = arena.depends(l, b) && !arena.depends(l, bp);
        const bool rp = arena.depends(r, bp) && !arena.depends(r, b), rb = arena.depends(r, b) && !arena.depends(r, bp);
        std::pair<Id, Id> here;
        if (lp && rb) here = {l, r}; else if (lb && rp) here = {r, l}; else return std::nullopt;
        if (pair && *pair != here) return std::nullopt;
        pair = here;
        continue;
      }
      if (n.op == "select" || n.op == "add" || n.op == "mul") todo.insert(todo.end(), n.args.begin(), n.args.end());
      else if (!arena.value(x) && n.op != "compare") return std::nullopt;
    }
    return pair;
  }

  std::optional<RankSum> rank_sum(Id x) {
    if (auto it = rank_sums.find(x); it != rank_sums.end()) return it->second;
    std::optional<RankSum> out = rank_sum_uncached(x);
    rank_sums.emplace(x, out);
    return out;
  }
  std::optional<RankSum> rank_sum_uncached(Id x) {
    const auto &n = arena.nodes[x];
    if (n.op != "fold" || n.tag != "Sum" || n.args.size() != 2 || n.data.size() != 2 || n.args[0] != arena.zero ||
        n.data[0].denominator() != 1 || n.data[1].denominator() != 1 || n.data[1] < 1)
      return std::nullopt;
    RankSum s;
    s.node = x;
    s.binder = Id(n.data[0].numerator().convert_to<uint64_t>());
    s.count = n.data[1].numerator().convert_to<size_t>();
    if (s.binder >= arena.nodes.size() || arena.nodes[s.binder].op != "var") return std::nullopt;
    const auto &body = arena.nodes[n.args[1]];
    if (body.op != "select" || body.args.size() != 3 || body.args[2] != arena.zero) return std::nullopt;
    s.payload = body.args[1];
    const auto &eq = arena.nodes[body.args[0]];
    if (eq.op != "compare" || eq.tag != "eq" || eq.args.size() != 2 || !eq.data.empty()) return std::nullopt;
    // R = K, or (K - R) / (R - K) = 0 with R's coefficient +-1.
    const auto is_rank = [&](Id r) {
      const auto &f = arena.nodes[r];
      return f.op == "fold" && f.tag == "Sum" && f.args.size() == 2 && f.args[0] == arena.zero && f.data.size() == 2 &&
             f.data[1] == Q(Z(s.count)) && arena.depends(r, s.binder);
    };
    Id rank = invalid;
    if (is_rank(eq.args[0]) && !arena.depends(eq.args[1], s.binder)) { rank = eq.args[0]; s.selector = eq.args[1]; }
    else if (is_rank(eq.args[1]) && !arena.depends(eq.args[0], s.binder)) { rank = eq.args[1]; s.selector = eq.args[0]; }
    else if (const auto zero = arena.value(eq.args[1]); zero && *zero == 0) {
      const auto &d = arena.nodes[eq.args[0]];
      if (d.op != "add" || d.args.size() != d.data.size()) return std::nullopt;
      Q c = 0;
      for (size_t j = 0; j < d.args.size(); ++j)
        if (is_rank(d.args[j]) && rank == invalid && (d.data[j] == 1 || d.data[j] == -1)) { rank = d.args[j]; c = d.data[j]; }
      if (rank == invalid) return std::nullopt;
      // c R + sum_j data_j t_j = 0 (the other terms), so R = sum_j (-data_j / c) t_j.
      std::vector<Id> terms;
      for (size_t j = 0; j < d.args.size(); ++j) {
        if (d.args[j] == rank) continue;
        if (arena.depends(d.args[j], s.binder)) return std::nullopt;
        terms.push_back(arena.mul({arena.constant(-d.data[j] / c), d.args[j]}));
      }
      s.selector = arena.add(terms);
    } else return std::nullopt;
    const auto &r = arena.nodes[rank];
    s.inner = Id(r.data[0].numerator().convert_to<uint64_t>());
    if (s.inner >= arena.nodes.size() || arena.nodes[s.inner].op != "var" || s.inner == s.binder) return std::nullopt;
    const Id p = r.args[1];
    const auto pair = order_pair(p, s.binder, s.inner);
    if (!pair) return std::nullopt;
    s.order_inner = pair->first; s.order = pair->second;
    // P is the stable descending "before" relation in every case (b' = b forces V(b') = V(b)).
    for (int rv = -1; rv <= 1; ++rv)
      for (int ri = -1; ri <= 1; ++ri) {
        if (ri == 0 && rv != 0) continue;
        std::unordered_map<Id, std::optional<Q>> memo;
        const auto v = predicate_at(p, s.binder, s.inner, s.order, s.order_inner, rv, ri, memo, 0);
        if (!v || *v != Q(rv > 0 || (rv == 0 && ri < 0))) return std::nullopt;
      }
    // The domains: both binders range over [0, count).
    for (Id v : {s.binder, s.inner}) {
      const auto &bd = arena.nodes[v].bounds;
      if (!bd || bd->first != 0 || bd->second != Q(Z(s.count - 1))) return std::nullopt;
    }
    return s;
  }

  // ---- proof ---------------------------------------------------------------------------------------------------
  struct Selection {
    Id root = invalid;          // the selected key T
    unsigned rank = 0;          // T = the rank-th largest key
    uint32_t universe = 0;
    std::vector<int64_t> index;  // per key of the universe (in universe order): its reference index d
    Id reference_order = invalid;  // the V template whose instances matched
  };

  std::optional<J> prove_unchecked(Id reference_value, Id kernel_normal) {
    // 0. Only a reference with a rank sum (an O(reference nodes) scan): every other family declines here.
    if (!contains_rank_sum(reference_value)) { last_failure = "reference_has_no_rank_sum"; return std::nullopt; }
    // 1. Selected keys: arguments of extractbits(x, lo, w) with lo + w <= 32 that are order statistics of the
    //    largest universe among them.
    std::vector<Id> order;
    std::unordered_map<Id, uint64_t> mask;
    {
      std::vector<std::pair<Id, bool>> todo{{kernel_normal, false}};
      std::unordered_set<Id> seen;
      while (!todo.empty()) {
        auto [x, done] = todo.back(); todo.pop_back();
        if (done) { order.push_back(x); continue; }
        if (!seen.insert(x).second) continue;
        arena.check();
        todo.emplace_back(x, true);
        for (Id y : arena.nodes[x].args) if (!seen.contains(y)) todo.emplace_back(y, false);
      }
    }
    std::vector<Id> candidates;
    for (Id x : order) {
      const auto &n = arena.nodes[x];
      if (n.op == "extractbits" && n.args.size() == 1 && n.data.size() == 2 && n.data[0] + n.data[1] <= 32)
        candidates.push_back(n.args[0]);
    }
    if (candidates.empty()) { last_failure = "no_low_field_of_a_packed_key"; return std::nullopt; }
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    size_t largest = 0;
    std::vector<std::pair<Id, Class>> classified;
    for (Id x : candidates)
      if (auto c = classify(x); c && c->os && c->sign == 1) {
        classified.emplace_back(x, *c);
        largest = std::max(largest, sets[c->set].size());
      }
    if (classified.empty() || largest < 2) { last_failure = "no_order_statistic_of_packed_keys"; return std::nullopt; }
    std::vector<Selection> roots;
    for (const auto &[x, c] : classified) {
      if (sets[c.set].size() != largest || (c.r > 0 && c.universe != c.set)) continue;
      if (!roots.empty() && roots.front().universe != c.set) { last_failure = "two_key_universes"; return std::nullopt; }
      Selection s; s.root = x; s.rank = c.r + c.i; s.universe = c.set;
      roots.push_back(s);
    }
    if (roots.empty() || roots.size() > root_limit) { last_failure = "selected_key_count"; return std::nullopt; }
    const auto &universe = sets[roots.front().universe];
    if (universe.size() < 2) { last_failure = "universe_too_small"; return std::nullopt; }
    for (const auto &s : roots)
      if (s.rank >= universe.size()) { last_failure = "rank_outside_universe"; return std::nullopt; }
    // Distinct keys: distinct low fields below 2^shift (checked by key_of) under one shift.
    {
      std::set<Q> lows;
      for (uint32_t k : universe)
        if (!lows.insert(keys[k].low).second || keys[k].shift != keys[universe.front()].shift) {
          last_failure = "equal_key_low_fields"; return std::nullopt;
        }
    }
    // 2. Every key's high field is the order-preserving encoding of a value.
    std::vector<Id> values;
    for (uint32_t k : universe) {
      const auto v = encoded_value(keys[k].high);
      if (!v) { last_failure = "key_high_field_not_an_order_preserving_encoding"; receipt["key"] = arena.render(keys[k].high, 6); return std::nullopt; }
      values.push_back(*v);
    }
    // 3. Masks of the selected keys over the kernel value; maximal single-key subexpressions.
    // A selected key is opaque: a later round's key contains the earlier ones (through its pops), but its
    // consumers depend on it alone.
    for (Id x : order) {
      uint64_t m = 0;
      for (size_t j = 0; j < roots.size(); ++j) if (roots[j].root == x) m |= uint64_t(1) << j;
      if (m == 0) for (Id y : arena.nodes[x].args) m |= mask.at(y);
      mask.emplace(x, m);
    }
    // 4. Reference rank sums (each recognized once), outermost reference rewrite with unrolled outer Sums.
    std::unordered_map<Id, Id> kernel_atoms;                 // maximal single-key kernel node -> atom
    std::map<std::pair<Id, Q>, Id> reference_atoms;          // (rank sum, K) -> atom
    std::map<Id, std::vector<int64_t>> order_index;          // V template -> key index map (per universe order)
    std::unordered_map<Id, std::vector<Id>> kernel_values;   // maximal kernel node -> per key value
    J proofs = J::array();

    // The kernel's maximal single-key subexpressions.
    std::vector<Id> maximal;
    {
      std::vector<Id> todo{kernel_normal};
      std::unordered_set<Id> seen;
      while (!todo.empty()) {
        const Id x = todo.back(); todo.pop_back();
        if (!seen.insert(x).second) continue;
        const uint64_t m = mask.at(x);
        if (m == 0) continue;
        if (std::popcount(m) == 1) { maximal.push_back(x); continue; }
        for (Id y : arena.nodes[x].args) todo.push_back(y);
      }
    }
    for (Id e : maximal) {
      const unsigned j = unsigned(std::countr_zero(mask.at(e)));
      const Selection &s = roots[j];
      std::vector<Id> at;
      for (uint32_t k : universe) {
        const auto v = value_at(e, s.root, keys[k], mask, uint64_t(1) << j);
        if (!v) { last_failure = "selection_not_decided_by_the_key_low_field"; receipt["node"] = arena.render(e, 4); return std::nullopt; }
        at.push_back(*v);
      }
      kernel_values.emplace(e, std::move(at));
    }

    // Matches a reference rank sum (with K = constant) to a kernel maximal node of the same rank.
    const auto match = [&](const RankSum &sum, const Q &k) -> std::optional<Id> {
      if (k.denominator() != 1 || k < 0) return std::nullopt;
      // Index map: key -> d with V(d) the key's value (the same Arena node).
      auto found = order_index.find(sum.order);
      if (found == order_index.end()) {
        std::unordered_map<Id, int64_t> instance;
        std::unordered_map<Id, Id> memo_b, memo_p;
        for (size_t d = 0; d < sum.count; ++d) {
          const Id c = arena.constant(Q(Z(d)));
          memo_b.clear(); memo_p.clear();
          const Id v = substitute(sum.order, sum.binder, c, memo_b), vp = substitute(sum.order_inner, sum.inner, c, memo_p);
          if (v != vp) return std::nullopt;    // V(b) and V(b') are one function of the index
          if (!instance.emplace(v, int64_t(d)).second) return std::nullopt;
        }
        std::vector<int64_t> index;
        for (size_t j = 0; j < universe.size(); ++j) {
          const auto it = instance.find(values[j]);
          if (it == instance.end()) return std::nullopt;
          index.push_back(it->second);
        }
        found = order_index.emplace(sum.order, std::move(index)).first;
      }
      const auto &index = found->second;
      if (index.size() != sum.count) return std::nullopt;
      // A bijection onto [0, count) with low fields decreasing in the index (ties: lowest index first).
      std::vector<std::pair<int64_t, Q>> by_index;
      for (size_t j = 0; j < universe.size(); ++j) by_index.emplace_back(index[j], keys[universe[j]].low);
      std::sort(by_index.begin(), by_index.end());
      for (size_t j = 0; j < by_index.size(); ++j) {
        if (by_index[j].first != int64_t(j)) return std::nullopt;
        if (j && !(by_index[j].second < by_index[j - 1].second)) return std::nullopt;
      }
      // A kernel selection of the same rank whose value at every key is the payload at the key's index.
      for (Id e : maximal) {
        const unsigned j = unsigned(std::countr_zero(mask.at(e)));
        if (Q(roots[j].rank) != k) continue;
        const auto &at = kernel_values.at(e);
        bool all = true;
        std::unordered_map<Id, Id> memo;
        for (size_t u = 0; u < universe.size() && all; ++u) {
          memo.clear();
          const Id f = substitute(sum.payload, sum.binder, arena.constant(Q(Z(index[u]))), memo);
          if (f == at[u]) continue;
          const auto fv = arena.value(f), kv = arena.value(at[u]);
          if (fv && kv) { all = *fv == *kv; continue; }
          all = checker.scalar.equal(checker.normalize(f), checker.normalize(at[u]));
        }
        if (all) return e;
      }
      return std::nullopt;
    };
    const auto atom_for = [&](Id e) {
      if (auto it = kernel_atoms.find(e); it != kernel_atoms.end()) return it->second;
      bool finite = true, pos = true, nn = true;
      for (Id v : kernel_values.at(e)) {
        finite = finite && arena.nodes[v].facts.finite; pos = pos && arena.nodes[v].facts.pos; nn = nn && arena.nodes[v].facts.nn;
      }
      const Id atom = arena.intern("atom", {}, {}, "rank_selection:" + std::to_string(e), {finite, finite && pos, finite && nn});
      kernel_atoms.emplace(e, atom);
      return atom;
    };

    // Reference rewrite. env: outer Sum binders unrolled to constants.
    std::map<std::pair<Id, std::vector<std::pair<Id, Id>>>, Id> rewrite_memo;
    std::function<std::optional<Id>(Id, const std::vector<std::pair<Id, Id>> &)> rewrite =
        [&](Id x, const std::vector<std::pair<Id, Id>> &env) -> std::optional<Id> {
      bool bound = false;
      for (const auto &[v, c] : env) bound = bound || arena.depends(x, v);
      const auto key = std::pair(x, bound ? env : std::vector<std::pair<Id, Id>>{});
      if (auto it = rewrite_memo.find(key); it != rewrite_memo.end()) return it->second;
      arena.check();
      const auto &n = arena.nodes[x];
      std::optional<Id> out;
      if (n.args.empty()) {
        out = x;
        for (const auto &[v, c] : env) if (v == x) out = c;
      } else if (auto sum = rank_sum(x)) {
        // K under the unrolled binders.
        Id k = sum->selector;
        for (const auto &[v, c] : env) { std::unordered_map<Id, Id> memo; k = substitute(k, v, c, memo); }
        const auto kv = arena.value(k);
        if (!kv) return std::nullopt;
        const auto akey = std::pair(x, *kv);
        if (auto it = reference_atoms.find(akey); it != reference_atoms.end()) out = it->second;
        else if (auto e = match(*sum, *kv)) {
          out = atom_for(*e);
          reference_atoms.emplace(akey, *out);
          proofs.push_back({{"rank", kv->numerator().str()}, {"keys", universe.size()}});
        } else { last_failure = "rank_sum_not_matched_to_a_kernel_selection"; return std::nullopt; }
      } else if (n.op == "fold" && n.tag == "Sum" && n.args.size() == 2 && n.data.size() == 2 && n.args[0] == arena.zero &&
                 n.data[1].denominator() == 1 && n.data[1] >= 1 && n.data[1] <= Q(unroll_limit) && contains_rank_sum(n.args[1])) {
        // Unroll a small outer Sum whose body contains a rank sum: sum_k' body(k').
        const Id binder = Id(n.data[0].numerator().convert_to<uint64_t>());
        std::vector<Id> terms;
        for (Z c = 0; c < n.data[1].numerator(); ++c) {
          auto inner = env;
          inner.emplace_back(binder, arena.constant(Q(c)));
          const auto t = rewrite(n.args[1], inner);
          if (!t) return std::nullopt;
          terms.push_back(*t);
        }
        out = arena.add(terms);
        ++arena.stats["rank_selection_unrolled_sums"];
      } else if (n.op == "fold") {
        if (bound || contains_rank_sum(x)) return std::nullopt;
        out = x;
      } else {
        std::vector<Id> args;
        bool changed = false;
        for (Id y : n.args) {
          const auto r = rewrite(y, env);
          if (!r) return std::nullopt;
          args.push_back(*r);
          changed = changed || *r != y;
        }
        out = changed ? checker.reapply(x, args) : x;
      }
      rewrite_memo.emplace(key, *out);
      return out;
    };
    const auto left = rewrite(reference_value, {});
    if (!left) { if (last_failure.empty()) last_failure = "reference_has_no_rank_sum"; return std::nullopt; }
    if (reference_atoms.empty()) { last_failure = "reference_has_no_rank_sum"; return std::nullopt; }
    // Kernel rewrite: every maximal single-key node must have been matched.
    std::unordered_map<Id, Id> right_memo;
    std::function<std::optional<Id>(Id)> kernel = [&](Id x) -> std::optional<Id> {
      const uint64_t m = mask.at(x);
      if (m == 0) return x;
      if (auto it = right_memo.find(x); it != right_memo.end()) return it->second;
      std::optional<Id> out;
      if (std::popcount(m) == 1) {
        const auto it = kernel_atoms.find(x);
        if (it == kernel_atoms.end()) { last_failure = "kernel_selection_without_reference_rank_sum"; return std::nullopt; }
        out = it->second;
      } else {
        std::vector<Id> args;
        for (Id y : arena.nodes[x].args) {
          const auto r = kernel(y);
          if (!r) return std::nullopt;
          args.push_back(*r);
        }
        out = checker.reapply(x, args);
      }
      right_memo.emplace(x, *out);
      return out;
    };
    const auto right = kernel(kernel_normal);
    if (!right) return std::nullopt;
    normalized_reference = true;
    const Id reference_rewritten = checker.normalize(*left, true), kernel_rewritten = checker.normalize(*right);
    if (!checker.scalar.equal(reference_rewritten, kernel_rewritten)) {
      last_failure = "rewritten_values_not_equal";
      receipt["left"] = arena.render(reference_rewritten, 5);
      receipt["right"] = arena.render(kernel_rewritten, 5);
      return std::nullopt;
    }
    ++arena.stats["rank_selection_proofs"];
    return J{{"method", "rank_selection_by_order_statistics_of_packed_keys"},
             {"selected_keys", roots.size()}, {"keys", universe.size()}, {"key_shift", keys[universe.front()].shift},
             {"kernel_selections", kernel_atoms.size()}, {"reference_rank_sums", std::move(proofs)},
             {"order", "value descending, lower index first (order-preserving key encoding, distinct low fields)"}};
  }

  // Whether x's DAG holds a rank sum (Fold bodies included). Memoized, iterative post-order. O(nodes).
  std::unordered_map<Id, bool> rank_sum_below;
  bool contains_rank_sum(Id root) {
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    while (!todo.empty()) {
      const auto [x, ready] = todo.back();
      todo.pop_back();
      if (rank_sum_below.contains(x)) continue;
      const auto &n = arena.nodes[x];
      if (!ready) {
        arena.check();
        todo.emplace_back(x, true);
        for (Id y : n.args) if (!rank_sum_below.contains(y)) todo.emplace_back(y, false);
        continue;
      }
      bool out = n.op == "fold" && bool(rank_sum(x));
      for (Id y : n.args) out = out || rank_sum_below.at(y);
      rank_sum_below.emplace(x, out);
    }
    return rank_sum_below.at(root);
  }
};

} // namespace rg
