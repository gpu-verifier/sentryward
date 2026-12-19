#pragma once
#include "core.hpp"
#include <functional>
#include <map>
#include <unordered_set>

namespace rg {

// Rule (Cauchy-Schwarz lower bound of a one-pass variance). For reals h_1..h_n,
// (sum_k h_k)^2 <= n sum_k h_k^2, and more generally, for weights w_k > 0,
// (sum_k c_k t_k)^2 <= (sum_k c_k^2 / w_k) (sum_k w_k t_k^2).
// A sum E = c0 + sum_i alpha_i P_i - sum_j beta_j L_j^2 + (terms proved nonnegative with positive
// coefficients) is >= c0 when every negative square beta_j L_j^2 is absorbed by positive square
// terms of E within their coefficients:
//  (a) L = e sum_k h_k and P = d sum_k h_k^2 (d > 0) are two Sum reductions over the same index set
//      (the same count n; as two Calls of one argument list, or two Folds whose bodies agree up to
//      their binders): L^2 <= (e^2 n / d) P, so beta L^2 is absorbed when alpha >= beta e^2 n / d;
//  (b) L = sum_k c_k t_k is an explicit sum and E holds alpha_k t_k^2 for every k (alpha_k > 0):
//      with w_k = alpha_k, beta L^2 <= beta (sum_k c_k^2 / alpha_k) (sum_k alpha_k t_k^2), so it is
//      absorbed when beta sum_k c_k^2 / alpha_k <= 1 (those square terms are then used up);
//  (c) L = sum_k c_k S_k is a sum of Sum Folds (or of chains of them) and E holds, for every k, a
//      distinct square Fold alpha_k Q_k over the same index set with S_k = e_k sum_u h_k(u),
//      Q_k = d_k sum_u h_k(u)^2 (d_k > 0): by (a), S_k^2 <= n_k r_k Q_k with r_k = e_k^2 / d_k; with
//      w_k = alpha_k / (n_k r_k), beta L^2 <= beta (sum_k c_k^2 n_k r_k / alpha_k) (sum_k alpha_k Q_k),
//      absorbed when beta sum_k c_k^2 n_k r_k / alpha_k <= 1 (those Q_k are then used up). A Sum Fold
//      with a nonzero seed is seed + sum_u body(u) (the Fold's definition), so a chain
//      fold(fold(...fold(0, b_1)..., b_m-1), b_m) is the sum of its m zero-seeded links; this is how a
//      per-thread partial sum over several unrolled loop steps is imported; a nonzero innermost seed
//      is one more link, a single term (n = 1). A link is matched by its binder, count and body
//      factors (both Folds bind the same variable), so E's chains count as square Folds only when
//      every link's body is d * H * H (then each link is nonnegative by itself and a used-up link
//      leaves the others nonnegative);
//  (d) L = sum_k c_k S_k with Sum Folds (or chains) S_k whose instances body(u), u = 0..n-1, are
//      existing terms of E with square terms alpha t^2: L is then the explicit sum of those instances
//      and (b) applies to it (the instances are rebuilt only from nodes that exist; Importer only).
//  (e) a product term k * L1 * L2 of two explicit sums with L2 = r * L1 term by term
//      (the same terms, every coefficient in the ratio r, r > 0) is k r L1^2: with c k r > 0 it is a
//      nonnegative square of E (a Welford update's delta * (x - new_mean), new_mean = mean + delta / n',
//      is (n' - 1) / n' delta^2). It is only counted as nonnegative, never used to absorb.
// E is > 0 when also c0 > 0, or a term proved positive keeps part of its coefficient after absorption
// (a used-up term can be cancelled exactly: a zero variance). The summands are any reals (a masked
// member is a real 0 and still counts in n), so only finiteness is needed. The coefficients are the
// exact rationals of the value: a reference that scales by a rounded 1/n has alpha < beta e^2 n / d
// and is declined. Returns 2 for a proved positive value, 1 for nonnegative, 0 otherwise.
// O(terms of E + links of E's chains + operands and links of each L (hash lookups) + nodes compared
// per reduction pair (bounded)).
struct VarianceDefinedness {
  Arena &arena;
  // (count n, ratio r) with L^2 <= n r P for two reductions L, P over one index set; set by the caller
  // (Calls need the Checker's specs; Folds need only the Arena).
  std::function<std::optional<std::pair<Z, Q>>(Id, Id)> reduction_pair;
  std::function<bool(Id)> reduction;
  // Rule (d): the instance of a Fold body at binder value u built only from existing reads, or invalid
  // (set by the Importer; empty elsewhere).
  std::function<Id(Id, Id, const Z &)> instance;
  explicit VarianceDefinedness(Arena &arena) : arena(arena) {
    reduction = [&](Id x) { return sum_fold(x); };
    reduction_pair = [&](Id l, Id p) { return fold_pair(l, p); };
  }

  // A pattern or value as coefficient * sorted factors.
  static std::pair<Q, std::vector<Id>> factors(const Arena &arena, Id p) {
    const auto &n = arena.nodes[p];
    if (n.op == "mul" && n.data.size() == 1 && !n.args.empty()) {
      std::vector<Id> fs = n.args;
      std::sort(fs.begin(), fs.end());
      return {n.data[0], std::move(fs)};
    }
    return {Q(1), {p}};
  }
  // e, d and whether hh = h ++ h as multisets.
  static std::optional<Q> square_ratio(const std::pair<Q, std::vector<Id>> &l, const std::pair<Q, std::vector<Id>> &p) {
    const auto &[e, h] = l;
    const auto &[d, hh] = p;
    if (d <= 0 || e == 0) return {};
    std::vector<Id> twice;
    twice.reserve(2 * h.size());
    for (Id f : h) { twice.push_back(f); twice.push_back(f); }
    std::sort(twice.begin(), twice.end());
    if (twice != hh) return {};
    return e * e / d;
  }

  bool sum_fold(Id x) const {
    const auto &n = arena.nodes[x];
    return n.op == "fold" && n.tag == "Sum" && n.args.size() == 2 && n.data.size() == 2 && n.facts.finite &&
           n.data[1].denominator() == 1 && n.data[1] > 0 && n.args[0] == arena.zero;
  }
  // A zero-seeded Sum Fold link: binder, count, body; or a single term (binder invalid, count 1).
  struct Link { Id binder; Z count; Id body; };
  // The links of a Sum Fold chain (one link for a plain Sum Fold), plus its innermost seed as a
  // single-term link when the seed is not zero; nothing when x is not a Sum Fold or a binder does
  // not range over [0, count - 1]. Bounded by `limit` links.
  std::optional<std::vector<Link>> links(Id x, size_t limit = 4096) const {
    std::vector<Link> result;
    Id cur = x;
    while (cur != arena.zero) {
      const auto &n = arena.nodes[cur];
      if (result.size() >= limit) return {};
      if (n.op != "fold") {
        if (result.empty() || !n.facts.finite) return {};
        result.push_back({invalid, Z(1), cur});
        break;
      }
      if (n.tag != "Sum" || n.args.size() != 2 || n.data.size() != 2 || !n.facts.finite ||
          n.data[0].denominator() != 1 || n.data[1].denominator() != 1 || n.data[1] <= 0)
        return {};
      const Id binder = n.data[0].numerator().convert_to<Id>();
      if (binder >= arena.nodes.size()) return {};
      const auto &v = arena.nodes[binder];
      if (v.op != "var" || v.data.size() != 2 || v.data[0] != 0 || v.data[1] != n.data[1] - 1) return {};
      result.push_back({binder, n.data[1].numerator(), n.args[1]});
      cur = n.args[0];
    }
    if (result.empty()) return {};
    return result;
  }
  // H of a square body d * H * H: half of each factor's even multiplicity, sorted; nothing otherwise.
  static std::optional<std::vector<Id>> square_root(const std::vector<Id> &hh) {
    if (hh.empty() || hh.size() % 2) return {};
    std::vector<Id> h;
    for (size_t i = 0; i < hh.size(); i += 2) {
      if (hh[i] != hh[i + 1]) return {};
      h.push_back(hh[i]);
    }
    return h;
  }

  // Structural equality of x and y with binder u of x identified with binder v of y (both bound by
  // the two Folds compared); every other node must be identical. Bounded (256 node pairs).
  bool alpha_equal(Id x, Id y, Id u, Id v, std::map<std::pair<Id, Id>, bool> &memo, size_t &work) const {
    if (x == y) return u == v || (!arena.depends(x, u) && !arena.depends(y, v));
    if (x == u || y == v) return x == u && y == v;
    if (auto it = memo.find({x, y}); it != memo.end()) return it->second;
    if (++work > 256) return false;
    const auto &m = arena.nodes[x], &n = arena.nodes[y];
    bool equal = m.op == n.op && m.tag == n.tag && m.data == n.data && m.args.size() == n.args.size() &&
                 m.op != "fold" && m.op != "var";
    for (size_t i = 0; equal && i < m.args.size(); ++i) equal = alpha_equal(m.args[i], n.args[i], u, v, memo, work);
    memo.emplace(std::pair(x, y), equal);
    return equal;
  }
  std::optional<std::pair<Z, Q>> fold_pair(Id l, Id p) const {
    if (!sum_fold(l) || !sum_fold(p) || arena.nodes[l].data[1] != arena.nodes[p].data[1]) return {};
    const Id u = arena.nodes[l].data[0].numerator().convert_to<Id>(), v = arena.nodes[p].data[0].numerator().convert_to<Id>();
    if (u >= arena.nodes.size() || v >= arena.nodes.size()) return {};
    auto lf = factors(arena, arena.nodes[l].args[1]), pf = factors(arena, arena.nodes[p].args[1]);
    const auto &[e, h] = lf;
    const auto &[d, hh] = pf;
    if (d <= 0 || e == 0 || hh.size() != 2 * h.size()) return {};
    // hh must be h ++ h up to the binders: match each factor of h twice in hh.
    std::vector<bool> used(hh.size(), false);
    std::map<std::pair<Id, Id>, bool> memo;
    size_t work = 0;
    for (Id f : h)
      for (int twice = 0; twice < 2; ++twice) {
        bool found = false;
        for (size_t k = 0; k < hh.size() && !found; ++k)
          if (!used[k] && alpha_equal(f, hh[k], u, v, memo, work)) used[k] = found = true;
        if (!found) return {};
      }
    return std::pair(arena.nodes[l].data[1].numerator(), e * e / d);
  }

  // Rule (e): r > 0 with q = r * p term by term (two explicit sums of the same terms), or nothing.
  // O(terms).
  std::optional<Q> proportional(Id p, Id q) const {
    const auto &l = arena.nodes[p], &m = arena.nodes[q];
    if (l.op != "add" || m.op != "add" || l.args.size() != m.args.size() || l.args.size() != l.data.size() ||
        m.args.size() != m.data.size() || l.args.empty() || l.data[0] == 0) return {};
    const Q r = m.data[0] / l.data[0];
    if (r <= 0) return {};
    for (size_t k = 0; k < l.args.size(); ++k)
      if (l.args[k] != m.args[k] || m.data[k] != r * l.data[k]) return {};
    return r;
  }
  Positivity positivity(Id x) {
    const auto &n = arena.nodes[x];
    if (n.op != "add" || !n.facts.finite || n.args.size() != n.data.size()) return Positivity::unknown;
    if (n.args.size() > 1u << 16) return Positivity::unknown;
    ++arena.stats["variance_definedness_attempts"];
    Q constant = 0;
    // Terms proved positive (positive coefficient). One counts for strict positivity only if absorption
    // left part of it: a square term used up by (b), or a reduction whose whole coefficient (a) spent,
    // may be exactly cancelled (a zero variance), so it proves nothing beyond nonnegativity.
    std::vector<std::pair<Id, Id>> positives;  // (term, base of the square term or invalid)
    // reduction: a Sum Call or Fold of E (rule (a)), or invalid for a link of a chain of E (rule (c));
    // square_link: a link d * sum h^2 (nonnegative by itself).
    struct Budget { Id reduction; Q alpha; bool paired = false; bool square_link = false; Q d = 0; };
    std::vector<Budget> budgets;
    // (binder, count, H) of a square link of E -> its budget.
    std::map<std::tuple<Id, Z, std::vector<Id>>, size_t> square_links;
    size_t link_total = 0;
    // Registers the links of term t (coefficient c > 0) when every one is a square link; reuses the
    // budget of a plain Sum Fold term already registered for rule (a).
    auto register_links = [&](Id t, const Q &c, std::optional<size_t> own) -> bool {
      const auto ls = links(t);
      if (!ls || link_total + ls->size() > (1u << 16)) return false;
      std::vector<std::pair<std::tuple<Id, Z, std::vector<Id>>, Q>> keys;
      for (const auto &l : *ls) {
        auto [d, hh] = factors(arena, l.body);
        auto h = square_root(hh);
        if (d <= 0 || !h) return false;
        keys.emplace_back(std::tuple(l.binder, l.count, std::move(*h)), d);
      }
      link_total += ls->size();
      for (auto &[key, d] : keys) {
        size_t index;
        if (own && keys.size() == 1) index = *own;
        else { index = budgets.size(); budgets.push_back({invalid, c}); }
        budgets[index].square_link = true;
        budgets[index].d = d;
        square_links.emplace(std::move(key), index);  // a repeated key keeps its first budget
      }
      return true;
    };
    std::unordered_set<Id> chain_terms;  // terms registered as chains of several links
    std::unordered_map<Id, Q> squares_of;  // t -> alpha of a term alpha * t^2
    struct Square { Id base; Q beta; };
    std::vector<Square> negatives;
    size_t proportional_squares = 0;
    for (size_t i = 0; i < n.args.size(); ++i) {
      arena.check();
      const Id t = n.args[i];
      const Q &c = n.data[i];
      const auto &tn = arena.nodes[t];
      if (!tn.facts.finite) return Positivity::unknown;
      if (auto v = arena.value(t)) { constant += c * *v; continue; }
      const bool square = tn.op == "mul" && tn.data.size() == 1 && tn.args.size() == 2 && tn.args[0] == tn.args[1];
      if (square && c * tn.data[0] < 0) { negatives.push_back({tn.args[0], -(c * tn.data[0])}); continue; }
      // (e) a positive multiple of a square written as a product of two proportional sums.
      if (!square && tn.op == "mul" && tn.data.size() == 1 && tn.args.size() == 2 && tn.facts.finite && !tn.facts.nn)
        if (auto r = proportional(tn.args[0], tn.args[1]); r && c * tn.data[0] * *r > 0) {
          ++proportional_squares;
          continue;
        }
      if (c <= 0) return Positivity::unknown;
      if (square && c * tn.data[0] > 0) squares_of[tn.args[0]] += c * tn.data[0];
      std::optional<size_t> own;
      if (reduction(t)) { own = budgets.size(); budgets.push_back({t, c}); }
      bool chain = false;
      if (tn.op == "fold" && tn.tag == "Sum") {
        const size_t before = budgets.size();
        if (register_links(t, c, own) && budgets.size() > before) { chain = true; chain_terms.insert(t); }
      }
      // A chain's own positivity is not used: its links can be used up separately.
      if (tn.facts.nn || chain) { if (tn.facts.pos && !chain) positives.emplace_back(t, square ? tn.args[0] : invalid); }
      else if (!reduction(t)) return Positivity::unknown;  // a reduction is nonnegative only if a pairing shows it
    }
    // Without negative squares only rule (e) can decide what the term Facts did not.
    if (negatives.empty() && proportional_squares == 0) return Positivity::unknown;
    if (proportional_squares) arena.stats["variance_definedness_proportional_squares"] += proportional_squares;
    for (const auto &sq : negatives) {
      bool absorbed = false;
      // (a) a reduction pair.
      if (reduction(sq.base))
        for (auto &b : budgets) {
          const auto r = reduction_pair(sq.base, b.reduction);
          if (!r) continue;
          const Q need = sq.beta * Q(r->first) * r->second;
          if (b.alpha < need) continue;
          b.alpha -= need; b.paired = absorbed = true;
          break;
        }
      // (b) an explicit sum against the square terms of its own terms.
      if (!absorbed && arena.nodes[sq.base].op == "add" && arena.nodes[sq.base].args.size() == arena.nodes[sq.base].data.size()) {
        const auto &l = arena.nodes[sq.base];
        Q weight = 0;
        // The bound sums over distinct terms t_k (a repeated term would use its square twice).
        std::unordered_set<Id> distinct(l.args.begin(), l.args.end());
        bool covered = distinct.size() == l.args.size();
        for (size_t k = 0; k < l.args.size() && covered; ++k) {
          auto it = squares_of.find(l.args[k]);
          if (it == squares_of.end() || it->second <= 0 || arena.value(l.args[k])) covered = false;
          else weight += l.data[k] * l.data[k] / it->second;
        }
        if (covered && sq.beta * weight <= 1) {
          for (Id t : l.args) squares_of[t] = 0;  // used up
          absorbed = true;
        }
      }
      // (c) a sum of Sum Folds (or chains) against distinct square links of E.
      if (!absorbed && !square_links.empty()) {
        std::vector<std::pair<Id, Q>> terms;
        // L, or k * L' for a scaled single factor L' (beta L^2 = beta k^2 L'^2).
        Id base = sq.base;
        Q scale = 1;
        if (const auto &m = arena.nodes[base]; m.op == "mul" && m.data.size() == 1 && m.args.size() == 1) {
          scale = m.data[0];
          base = m.args[0];
        }
        const auto &l = arena.nodes[base];
        if (l.op == "add" && l.args.size() == l.data.size())
          for (size_t k = 0; k < l.args.size(); ++k) terms.emplace_back(l.args[k], scale * l.data[k]);
        else terms.emplace_back(base, scale);
        Q weight = 0;
        std::vector<size_t> used;
        std::unordered_set<size_t> seen;
        bool covered = true;
        for (size_t k = 0; k < terms.size() && covered; ++k) {
          arena.check();
          const auto ls = links(terms[k].first);
          if (!ls) { covered = false; break; }
          for (const auto &link : *ls) {
            auto [e, h] = factors(arena, link.body);
            auto it = square_links.find(std::tuple(link.binder, link.count, h));
            if (e == 0 || it == square_links.end() || !seen.insert(it->second).second) { covered = false; break; }
            const auto &b = budgets[it->second];
            if (b.alpha <= 0) { covered = false; break; }
            weight += terms[k].second * terms[k].second * e * e / b.d * Q(link.count) / b.alpha;
            used.push_back(it->second);
          }
        }
        if (covered && sq.beta * weight <= 1) {
          for (size_t i : used) { budgets[i].alpha = 0; budgets[i].paired = true; }
          ++arena.stats["variance_definedness_link_absorptions"];
          absorbed = true;
        }
      }
      // (d) Sum Folds (or chains) whose instances are explicit terms of E with square terms.
      if (!absorbed && instance && !squares_of.empty()) {
        Id base = sq.base;
        Q scale = 1;
        if (const auto &m = arena.nodes[base]; m.op == "mul" && m.data.size() == 1 && m.args.size() == 1) {
          scale = m.data[0];
          base = m.args[0];
        }
        std::vector<std::pair<Id, Q>> terms;
        if (const auto &l = arena.nodes[base]; l.op == "add" && l.args.size() == l.data.size())
          for (size_t k = 0; k < l.args.size(); ++k) terms.emplace_back(l.args[k], scale * l.data[k]);
        else terms.emplace_back(base, scale);
        Q weight = 0;
        bool covered = true, folded = false;
        size_t points = 0;
        std::vector<Id> used;
        std::unordered_set<Id> distinct;
        // One explicit term c * v of L: v = e * t (or a zero) with a square term alpha t^2 of E.
        auto point = [&](Id v, const Q &c) {
          if (++points > 8192) { covered = false; return; }
          if (auto value = arena.value(v)) { if (*value != 0) covered = false; return; }
          Q e = 1;
          if (const auto &m = arena.nodes[v]; m.op == "mul" && m.data.size() == 1 && m.args.size() == 1) {
            e = m.data[0];
            v = m.args[0];
          }
          auto it = squares_of.find(v);
          if (it == squares_of.end() || it->second <= 0 || !distinct.insert(v).second) { covered = false; return; }
          weight += c * c * e * e / it->second;
          used.push_back(v);
        };
        for (size_t k = 0; k < terms.size() && covered; ++k) {
          const auto ls = links(terms[k].first);
          if (!ls) { point(terms[k].first, terms[k].second); continue; }
          folded = true;
          for (size_t j = 0; j < ls->size() && covered; ++j) {
            const Link link = (*ls)[j];
            if (link.binder == invalid) { point(link.body, terms[k].second); continue; }
            for (Z u = 0; u < link.count && covered; ++u) {
              arena.check();
              const Id v = instance(link.body, link.binder, u);
              if (v == invalid) covered = false;
              else point(v, terms[k].second);
            }
          }
        }
        if (covered && folded && sq.beta * weight <= 1) {
          for (Id t : used) squares_of[t] = 0;  // used up
          ++arena.stats["variance_definedness_instance_absorptions"];
          absorbed = true;
        }
      }
      if (!absorbed) { ++arena.stats["variance_definedness_unabsorbed_squares"]; return Positivity::unknown; }
    }
    for (const auto &b : budgets)
      if (!b.square_link && !arena.nodes[b.reduction].facts.nn && !b.paired) return Positivity::unknown;
    if (constant < 0) return Positivity::unknown;
    ++arena.stats["variance_definedness_proofs"];
    bool positive = constant > 0;
    for (size_t i = 0; i < positives.size() && !positive; ++i) {
      const auto &[t, base] = positives[i];
      if (base != invalid) { positive = squares_of[base] > 0; continue; }
      const auto b = std::find_if(budgets.begin(), budgets.end(), [&](const Budget &x) { return x.reduction == t; });
      positive = b == budgets.end() || b->alpha > 0;
    }
    return positive ? Positivity::positive : Positivity::nonnegative;
  }
};

// The Arena-level bound (Folds and explicit sums), for constructors that hold no reduction specs;
// `instance` enables rule (d).
inline Positivity arena_variance_positivity(Arena &a, Id x, std::function<Id(Id, Id, const Z &)> instance = {}) {
  const auto &f = a.nodes[x].facts;
  if (f.finite && f.pos) return Positivity::positive;
  if (f.finite && f.nn) return Positivity::nonnegative;
  VarianceDefinedness bound(a);
  bound.instance = std::move(instance);
  return bound.positivity(x);
}

}  // namespace rg
