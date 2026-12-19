#pragma once
#include "core.hpp"
#include <cmath>

namespace rg {
// A product q * prod log(above_i) / prod log(below_j) of a rational q and natural logarithms of positive rationals
// (log2(c) is log(c) / log(2)). The value of a kernel's lg2(r / c) RN(ln 2) / (lg2(m) RN(ln 2)) * s at a constant r
// under ideal_real (lg2.approx and div.approx are the exact log2 and division, the rounded ln 2 literal is ln 2:
// Importer::ideal_rounded_operands), e.g. a relative-attention position bucket.
struct LogMonomial {
  Q q = 1;
  std::vector<Q> above, below;
};

// y as a LogMonomial: a product node's scalar and factors that are log(u) / log2(u) of u with a positive rational
// value(u), reciprocals of such logarithms, or factors with a rational value(f); or one such logarithm. Equal
// logarithms above and below cancel. Nothing for any other form. Builds no node. O(factors).
template <class Value>
std::optional<LogMonomial> log_monomial(const Arena &a, Id y, Value &&value) {
  LogMonomial m;
  const auto logarithm = [&](Id f, std::vector<Q> &numerator, std::vector<Q> &denominator) {
    const auto &l = a.nodes[f];
    if ((l.op != "log" && l.op != "log2") || l.args.size() != 1) return false;
    const std::optional<Q> c = value(l.args[0]);
    if (!c || *c <= 0) return false;
    numerator.push_back(*c);
    if (l.op == "log2") denominator.push_back(Q(2));
    return true;
  };
  const auto &n = a.nodes[y];
  std::vector<Id> factors;
  if (n.op == "mul" && n.data.size() == 1) { m.q = n.data[0]; factors = n.args; }
  else factors = {y};
  for (Id f : factors) {
    if (logarithm(f, m.above, m.below)) continue;
    const auto &r = a.nodes[f];
    if (r.op == "recip" && r.args.size() == 1 && logarithm(r.args[0], m.below, m.above)) continue;
    if (n.op != "mul") return {};
    const std::optional<Q> v = value(f);
    if (!v) return {};
    m.q *= *v;
  }
  for (size_t i = 0; i < m.above.size();) {
    auto it = std::find(m.below.begin(), m.below.end(), m.above[i]);
    if (it == m.below.end()) { ++i; continue; }
    m.below.erase(it); m.above.erase(m.above.begin() + i);
  }
  return m;
}

// Rule (integral rounding of a logarithm ratio): for rationals a > 0, b > 0, b != 1 and q = n / d (d > 0),
// y = q log(a) / log(b) = q log_b(a) has
//   floor(y) = k  iff  d k <= n log_b(a) < d (k + 1)  iff  b^(d k) <= a^n < b^(d (k + 1))   (b > 1),
// an exact comparison of rational powers (for b < 1, log(a) / log(b) = log(1/a) / log(1/b) first). A floating estimate
// only proposes k; each candidate is checked by the exact comparison, and no candidate passing is a decline. A
// monomial without logarithms is the rational q. Any other monomial, and powers above power_bits bits, decline. Exact.
// O(1) big-integer powers.
inline std::optional<Z> log_monomial_floor(Arena &a, const LogMonomial &m) {
  constexpr size_t power_bits = 1 << 16;
  if (m.above.empty() && m.below.empty()) return floorq(m.q);
  if (m.above.size() != 1 || m.below.size() != 1) return {};
  if (m.q == 0) return Z(0);
  Q base = m.below[0], argument = m.above[0];
  if (base == 1) return {};
  if (argument == 1) return Z(0);
  if (base < 1) { base = Q(1) / base; argument = Q(1) / argument; }
  const Z num = m.q.numerator(), den = m.q.denominator();
  const auto bits = [](const Q &x) {
    return Z(boost::multiprecision::msb(boost::multiprecision::abs(x.numerator())) +
             boost::multiprecision::msb(x.denominator()) + 2);
  };
  // x^e for an integer e (negative: the reciprocal); nothing beyond power_bits.
  const auto power = [&](const Q &x, Z e) -> std::optional<Q> {
    const bool inverse = e < 0;
    if (inverse) e = -e;
    if (e > Z(power_bits) || bits(x) * e > Z(power_bits)) return {};
    const unsigned k = e.convert_to<unsigned>();
    const Q r(Z(boost::multiprecision::pow(x.numerator(), k)), Z(boost::multiprecision::pow(x.denominator(), k)));
    return inverse ? Q(1) / r : r;
  };
  const auto value = power(argument, num);
  if (!value) return {};
  const auto to_double = [](const Q &x) {
    return x.numerator().convert_to<double>() / x.denominator().convert_to<double>();
  };
  const double estimate = to_double(m.q) * std::log(to_double(argument)) / std::log(to_double(base));
  if (!std::isfinite(estimate) || std::fabs(estimate) > 1e6) return {};
  const Z k0 = Z(static_cast<long long>(std::floor(estimate)));
  for (const Z k : {k0, Z(k0 - 1), Z(k0 + 1)}) {
    const auto low = power(base, den * k), high = power(base, den * (k + 1));
    if (!low || !high) return {};
    if (*low <= *value && *value < *high) {
      ++a.stats["log_ratio_exact_roundings"];
      return k;
    }
  }
  return {};
}

// The sign (-1, 0, 1) of a monomial: sign(q) times sign(log c) = sign(c - 1) of each logarithm; nothing when a
// logarithm below is log(1) = 0. Exact. O(logarithms).
inline std::optional<int> log_monomial_sign(const LogMonomial &m) {
  int s = m.q > 0 ? 1 : m.q < 0 ? -1 : 0;
  for (const Q &c : m.below) {
    if (c == 1) return {};
    if (c < 1) s = -s;
  }
  for (const Q &c : m.above) {
    if (c == 1) return 0;
    if (c < 1) s = -s;
  }
  return s;
}

// ceil(y) = -floor(-y) of a closed log monomial y (Arena::value of each logarithm's argument); nothing otherwise.
inline std::optional<Z> log_ratio_ceil(Arena &a, Id y) {
  auto m = log_monomial(a, y, [&](Id x) { return a.value(x); });
  if (!m || (m->above.empty() && m->below.empty())) return {};
  m->q = -m->q;
  if (const auto k = log_monomial_floor(a, *m)) return Z(-*k);
  return {};
}
}  // namespace rg

namespace rg {
// One node of an exact point evaluation (enumerated_range's exact-point pass) whose operands include a log monomial:
// ceil / floor of a monomial (log_monomial_floor), or a comparison of a monomial with zero (log_monomial_sign). value
// evaluates an operand at the point. Nothing when the operands are rational (the ordinary rule applies) or not of this
// form. Exact. O(factors) plus O(1) powers.
template <class Value>
std::optional<Q> log_ratio_point(Arena &a, const std::string &op, const std::string &tag, const std::vector<Id> &args,
                                 Value &&value) {
  if ((op == "ceil" || op == "floor") && args.size() == 1) {
    if (value(args[0])) return {};
    auto m = log_monomial(a, args[0], value);
    if (!m) return {};
    if (op == "ceil") m->q = -m->q;
    const auto k = log_monomial_floor(a, *m);
    if (!k) return {};
    return Q(op == "ceil" ? Z(-*k) : *k);
  }
  if (op == "compare" && args.size() == 2) {
    const auto l = value(args[0]), r = value(args[1]);
    if ((l && r) || (!l && !r)) return {};
    const bool right_zero = r && *r == 0;
    if (!right_zero && !(l && *l == 0)) return {};
    const auto m = log_monomial(a, args[right_zero ? 0 : 1], value);
    if (!m) return {};
    const auto s = log_monomial_sign(*m);
    if (!s) return {};
    const int d = right_zero ? *s : -*s;  // sign of left - right
    std::optional<bool> truth;
    if (tag == "eq") truth = d == 0; else if (tag == "ne") truth = d != 0;
    else if (tag == "lt") truth = d < 0; else if (tag == "le") truth = d <= 0;
    else if (tag == "gt") truth = d > 0; else if (tag == "ge") truth = d >= 0;
    if (!truth) return {};
    ++a.stats["log_ratio_exact_signs"];
    return Q(*truth ? 1 : 0);
  }
  return {};
}
}  // namespace rg

namespace rg {
// Whether the DAG of x has a log / log2 node (at most 4096 nodes visited; false beyond). O(nodes visited).
inline bool has_logarithm(const Arena &a, Id x) {
  std::vector<Id> todo{x};
  std::unordered_set<Id> seen{x};
  while (!todo.empty() && seen.size() <= 4096) {
    const Id id = todo.back(); todo.pop_back();
    const auto &n = a.nodes[id];
    if (n.op == "log" || n.op == "log2") return true;
    for (Id c : n.args) if (seen.insert(c).second) todo.push_back(c);
  }
  return false;
}
}  // namespace rg
