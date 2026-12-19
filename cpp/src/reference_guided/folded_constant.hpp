#pragma once
// The folded-constant reading (ideal_real).
//
// A program often holds a constant that its compiler or its author folded and rounded: the f32 value of 1/3072
// (a mean), of -5 log2(e) (a scale folded into an exp2), of -2 log2(base) / dim (a Python float rounded into a
// tensor operation). The other side of the comparison may spell the same constant exactly: a division by 3072, an
// exp, a logarithm of a bound scalar parameter. Read literally, the two sides then differ by the constant's
// rounding error (about 2^-24 relative in binary32) and no output is equal.
//
// The reading: a floating literal k of one side, used as an operand of a floating arithmetic operation (Add,
// Subtract, Multiply, Fma, Divide, Reciprocal: the operations the ideal_real reading makes exact), is read as the
// exact real constant r when
//   - r is a constant of the other side's comparison at a matching position (FoldedConstants::collect: the value
//     of a constant subexpression, the reciprocal of a constant divisor, or the base-changed coefficient of a
//     constant-scaled exponent; see there), built only from literals and bound scalar parameters with exact
//     operations and logarithms, never from a value that depends on an input or a coordinate;
//   - k is the correctly rounded value of r in k's own format (f64, f32, f16 or bf16), rounding to nearest, ties
//     to even (the IEEE default every compiler and Python use to fold a constant): RN(r) is decided from a rigorous
//     rational enclosure of r (ConstantEnclosure) whose two ends round to the same value; an enclosure that
//     straddles a rounding boundary decides nothing (the literal is kept);
//   - r has no finite binary spelling: it is not a dyadic rational m 2^e (a non-dyadic rational such as 1/3072,
//     or an irrational such as log2(10^6) or 5 / ln 2). A dyadic constant is a value of some binary format, so a
//     literal that differs from it is a different constant, not its rounded spelling (e.g. 1.0 is never read as
//     1 + 2^-60; rounding a dyadic constant to a narrower format is the constant-conversion reading's case);
//   - k != r (a literal that equals r needs no reading), and no other candidate r' != r rounds to k (ambiguous:
//     kept).
// Never applied to a literal used by a comparison, a selection, a bit operation, a conversion or an integer
// operation (they read the binary value), and never to a value that is not a literal. Counted as
// folded_constant_readings (applications), folded_constant_candidates (distinct exact constants considered),
// folded_constant_ambiguous and folded_constant_undecided.
//
// It is an idealization of the same kind as the rounded ln 2 / log2(e) literals (Importer::ideal_rounded_operands)
// and the constant-conversion reading: the literal is the program's spelling of r, and the comparison checks the
// program with r in its place. A k that is not RN(r) is never read as r.
#include "core.hpp"
#include "constant_conversion.hpp"
#include "import_types.hpp"
#include "input.hpp"
#include "sentryward/equivalence/float_from_chars.h"
#include <map>
#include <regex>
#include <set>
#include <bit>
#include <cmath>
#include <optional>
#include <unordered_map>

namespace rg {

// A closed rational interval [lo, hi] that contains a constant's exact real value.
struct Enclosure {
  Q lo, hi;
};

// Rigorous rational enclosures of constant Arena values: const, add, mul, recip, log and log2 of constants (ln 2
// included), with every bound rounded outward to dyadics of kBits fractional bits (relative error far below
// 2^-200 for the magnitudes of folded constants). Anything else (an atom, a read, an index, exp, a function the
// enclosure does not bound): nullopt, so the node is no constant here. Memoized per node; O(nodes) per query plus
// O(kBits^2 / 3) digit work per logarithm.
class ConstantEnclosure {
public:
  static constexpr unsigned kBits = 256;
  explicit ConstantEnclosure(const Arena &a) : arena_(a) {}
  std::optional<Enclosure> of(Id n, unsigned depth = 0) {
    if (const auto it = memo_.find(n); it != memo_.end()) return it->second;
    auto result = compute(n, depth);
    memo_.emplace(n, result);
    return result;
  }

  // floor (or ceil) of q * 2^kBits, divided by 2^kBits: q rounded outward to the dyadic grid. O(digits).
  static Q grid(const Q &q, bool up) {
    const Z scaled = q.numerator() * pow2(kBits);
    Z f = floorz(scaled, q.denominator());
    if (up && f * q.denominator() != scaled) f += 1;
    return Q(f, pow2(kBits));
  }
  // Natural logarithm of a positive rational, as an enclosure. ln q = e ln 2 + 2 atanh(z), q = m 2^e with
  // m in [1, 2) and z = (m - 1) / (m + 1) in [0, 1/3): the series sum_k z^(2k+1) / (2k+1) in fixed point with
  // every term floored (lower sum) and ceiled (upper sum); its tail after the last term t is below
  // t z^2 / (1 - z^2) <= t / 8. O(kBits / 3) terms.
  static std::optional<Enclosure> natural_log(const Q &q) {
    if (q <= 0) return std::nullopt;
    if (q == 1) return Enclosure{Q(0), Q(0)};
    const long e = binade(q);
    const Q m = q / pow2_signed(e);
    const auto log_m = atanh_series((m - 1) / (m + 1));
    const auto log2 = ln2();
    Enclosure r;
    const Q ek(e);
    if (e >= 0) { r.lo = log2.lo * ek + log_m.lo; r.hi = log2.hi * ek + log_m.hi; }
    else { r.lo = log2.hi * ek + log_m.lo; r.hi = log2.lo * ek + log_m.hi; }
    return r;
  }
  static Enclosure ln2() {
    static const Enclosure value = atanh_series(Q(1, 3));
    return value;
  }
  static Enclosure outward(Q lo, Q hi) { return {grid(lo, false), grid(hi, true)}; }
  static Enclosure scale(const Enclosure &x, const Q &c) {
    return c >= 0 ? Enclosure{x.lo * c, x.hi * c} : Enclosure{x.hi * c, x.lo * c};
  }
  static Enclosure product(const Enclosure &x, const Enclosure &y) {
    const Q c[4] = {x.lo * y.lo, x.lo * y.hi, x.hi * y.lo, x.hi * y.hi};
    return {*std::min_element(c, c + 4), *std::max_element(c, c + 4)};
  }
  static Enclosure product_outward(const Enclosure &x, const Enclosure &y) {
    const auto p = product(x, y);
    return outward(p.lo, p.hi);
  }
  // ln x (base2: log2 x) of a positive enclosure x; nullopt unless x > 0.
  static std::optional<Enclosure> logarithm(const Enclosure &x, bool base2) {
    if (x.lo <= 0) return std::nullopt;
    const auto lo = natural_log(x.lo), hi = natural_log(x.hi);
    if (!lo || !hi) return std::nullopt;
    if (!base2) return outward(lo->lo, hi->hi);
    // log2 x = ln x / ln 2 with ln 2 in [l, h], 0 < l: each end divided by the end of ln 2 that keeps it outward.
    const auto l2 = ln2();
    const Q low = lo->lo >= 0 ? lo->lo / l2.hi : lo->lo / l2.lo;
    const Q high = hi->hi >= 0 ? hi->hi / l2.lo : hi->hi / l2.hi;
    return outward(low, high);
  }

private:
  const Arena &arena_;
  std::unordered_map<Id, std::optional<Enclosure>> memo_;

  // 2 atanh(z) = ln((1 + z) / (1 - z)) for a rational z in [0, 1/3]. O(kBits / 3) terms.
  static Enclosure atanh_series(const Q &z) {
    if (z == 0) return {Q(0), Q(0)};
    const Z one = pow2(kBits);
    const auto fixed = [&](const Q &q, bool up) {
      const Z s = q.numerator() * one;
      Z f = floorz(s, q.denominator());
      if (up && f * q.denominator() != s) f += 1;
      return f;
    };
    const Z z_lo = fixed(z, false), z_hi = fixed(z, true);
    const Z z2_lo = floorz(z_lo * z_lo, one), z2_hi = -floorz(-(z_hi * z_hi), one);
    Z p_lo = z_lo, p_hi = z_hi, sum_lo = 0, sum_hi = 0;
    for (unsigned k = 0; p_hi > 0; ++k) {
      const Z d = Z(2 * k + 1);
      sum_lo += floorz(p_lo, d);
      sum_hi += -floorz(-p_hi, d);
      p_lo = floorz(p_lo * z2_lo, one);
      p_hi = -floorz(-(p_hi * z2_hi), one);
      if (k > 4 * kBits) break;
    }
    // Tail: every later term is at most the next power p_hi (already 0 or below one unit) times 9/8.
    sum_hi += p_hi + 2;
    return {Q(2 * sum_lo, one), Q(2 * sum_hi, one)};
  }


  std::optional<Enclosure> compute(Id n, unsigned depth) {
    if (depth > 64) return std::nullopt;
    const auto &node = arena_.nodes[n];
    if (const auto v = arena_.value(n)) return Enclosure{*v, *v};
    if (!node.free.empty()) return std::nullopt;
    if (node.op == "add" && node.args.size() == node.data.size()) {
      Enclosure sum{Q(0), Q(0)};
      for (size_t i = 0; i < node.args.size(); ++i) {
        const auto x = of(node.args[i], depth + 1);
        if (!x) return std::nullopt;
        const auto t = scale(*x, node.data[i]);
        sum.lo += t.lo; sum.hi += t.hi;
      }
      return outward(sum.lo, sum.hi);
    }
    if (node.op == "mul" && node.data.size() == 1) {
      Enclosure p{node.data[0], node.data[0]};
      for (const Id f : node.args) {
        const auto x = of(f, depth + 1);
        if (!x) return std::nullopt;
        p = product(p, *x);
        p = outward(p.lo, p.hi);
      }
      return p;
    }
    if (node.op == "recip" && node.args.size() == 1) {
      const auto x = of(node.args[0], depth + 1);
      if (!x || (x->lo <= 0 && x->hi >= 0)) return std::nullopt;
      return outward(Q(1) / x->hi, Q(1) / x->lo);
    }
    if ((node.op == "log" || node.op == "log2") && node.args.size() == 1) {
      const auto x = of(node.args[0], depth + 1);
      if (!x) return std::nullopt;
      return logarithm(*x, node.op == "log2");
    }
    return std::nullopt;
  }
};

// q rounded to the nearest value of format f, ties to even (IEEE roundTiesToEven, gradual underflow); nullopt on
// overflow (a magnitude that rounds above the largest finite value). O(digits).
inline std::optional<Q> round_nearest_even(const Q &q, const ConstantConversionFormat &f) {
  if (q == 0) return Q(0);
  const bool negative = q < 0;
  const Q magnitude = negative ? -q : q;
  const Q rounded = round_magnitude_to_grid(magnitude, f.precision, f.emin, 'n', negative);
  if (rounded > largest_finite(f)) return std::nullopt;
  return negative ? -rounded : rounded;
}

// RN_f(r) of a constant with enclosure x, when both ends round to the same value (rounding is monotone, so every
// value in between rounds to it too); nullopt otherwise (undecided) or on overflow. O(digits).
inline std::optional<Q> rounded_constant(const Enclosure &x, const ConstantConversionFormat &f) {
  const auto lo = round_nearest_even(x.lo, f), hi = round_nearest_even(x.hi, f);
  if (!lo || !hi || *lo != *hi) return std::nullopt;
  return lo;
}

// The exact constants one side offers the other side's literals (FoldedConstantTable::scan of that side's raw
// document; nothing is built in the Arena until a literal is read as one, so a comparison without a reading
// builds no extra node). Three kinds, each "a constant the comparison matches at that position":
//  - value: a floating Add, Subtract, Multiply, Fma, Negate, Divide, Reciprocal, Log, Log2 or PtxLog2 whose
//    operands are all constants (literals, bound scalar parameters `parameter_constants`, and such operations): the
//    operation's exact value, e.g. -2 log2(base) / 128 (another side's literal in the same arithmetic role);
//  - reciprocal: 1/c of the constant divisor c of a floating Divide x / c (another side's x * k);
//  - exponent coefficient: an Exp (Exp2) whose argument is a product of constant factors with product c and at
//    least one other factor; c / ln 2 (c ln 2) is the coefficient of the same exponent in base 2 (e): another side's
//    exp2(k x) (exp(k x)) is that exponent when k reads as it. Used only by a Multiply of that other side's
//    exponent argument in the other base (exponent_operations: a Multiply in the product tree of an Exp2's
//    argument reads c / ln 2, of an Exp's argument c ln 2), never by a literal outside an exponent.
// The reference offers all three kinds. The kernel offers values only (`all_kinds` false): the exact results of
// operations it performs on literals and bound parameters, e.g. lg2.approx(base) * -2 / dim, which a reference's
// folded Python float stands for. A kernel's reciprocal or exponent coefficient would be built from a kernel literal
// that is itself rounded, so reading a reference literal as it would only move that rounding to the reference.
// Edges: none, a bit cast of an integer constant to f32 / f64, or a conversion that is exact for the constant
// (the value is a value of the destination format); anything else is no constant here. O(raw nodes) per scan.
// Whether an enclosure is one dyadic rational m 2^e (a value with a finite binary spelling). O(digits).
inline bool dyadic_point(const Enclosure &x) {
  if (x.lo != x.hi) return false;
  const Z &d = x.lo.denominator();
  return (d & (d - 1)) == 0;
}

class FoldedConstantTable {
public:
  struct Candidate {
    enum Role { value, reciprocal, natural_exponent, binary_exponent } role = value;
    Id raw = invalid;            // value: the node; reciprocal: the divisor's node
    std::string edge;            // reciprocal: the divisor edge's conversion
    Q coefficient;               // exponent roles: c
    Enclosure exact;             // an enclosure of r
    std::optional<Id> built;     // r in the Arena, once a literal was read as it
    std::map<std::string, bool> checked;  // format -> whether the built r rounds to its key there
  };
  std::vector<Candidate> candidates;
  // (format, RN_format(r)) -> the candidates r that round to it, distinct enclosures only.
  std::map<std::pair<std::string, Q>, std::vector<size_t>> by_rounding;

  // The Multiply nodes in the product tree (Multiply / Negate, edges without conversion) of an Exp ('e') or Exp2
  // ('2') argument of d: where a literal may read an exponent-coefficient constant of the other base. O(raw nodes).
  static std::unordered_map<Id, char> exponent_operations(const Document &d) {
    std::unordered_map<Id, char> marks;
    for (Id i = 0; i < d.nodes.size(); ++i) {
      const auto &n = d.nodes[i];
      if (n.kind != "Operation" || (n.name != "Exp" && n.name != "Exp2") || n.operands.size() != 1 ||
          !n.operands[0].conversion.empty()) continue;
      const char base = n.name == "Exp" ? 'e' : '2';
      std::vector<std::pair<Id, unsigned>> work{{n.operands[0].node, 0}};
      while (!work.empty()) {
        const auto [x, depth] = work.back();
        work.pop_back();
        const auto &m = d.nodes[x];
        if (depth > 32 || m.kind != "Operation" || !floating(m.type) || (m.name != "Multiply" && m.name != "Negate")) continue;
        if (m.name == "Multiply") {
          const auto [it, fresh] = marks.emplace(x, base);
          if (!fresh && it->second != base) it->second = '?';  // in exponents of both bases: neither
        }
        for (const auto &e : m.operands) if (e.conversion.empty()) work.push_back({e.node, depth + 1});
      }
    }
    return marks;
  }

  static FoldedConstantTable scan(const Document &d, const J &side_inputs, bool all_kinds) {
    FoldedConstantTable t;
    RawConstants raw(d, side_inputs);
    const auto add = [&](Candidate c) {
      if (dyadic_point(c.exact)) return;
      for (const char *format : {"f64", "f32", "f16", "bf16"}) {
        const auto f = constant_conversion_format(format);
        const auto rounded = rounded_constant(c.exact, *f);
        // A constant equal to its rounding needs no reading.
        if (!rounded || (c.exact.lo == c.exact.hi && c.exact.lo == *rounded)) continue;
        auto &list = t.by_rounding[{format, *rounded}];
        bool same = false;
        for (const auto k : list) same |= t.candidates[k].exact.lo == c.exact.lo && t.candidates[k].exact.hi == c.exact.hi;
        if (!same) list.push_back(t.candidates.size());
      }
      t.candidates.push_back(std::move(c));
    };
    static const std::set<std::string> exact_ops{"Add", "Subtract", "Multiply", "Fma", "Negate", "Divide",
                                                 "Reciprocal", "Log", "Log2", "PtxLog2"};
    for (Id i = 0; i < d.nodes.size(); ++i) {
      const auto &n = d.nodes[i];
      if (n.kind != "Operation" || !floating(n.type)) continue;
      if (exact_ops.contains(n.name))
        if (const auto v = raw.value(i)) add({Candidate::value, i, {}, {}, *v, {}});
      if (!all_kinds) continue;
      if (n.name == "Divide" && n.operands.size() == 2)
        if (const auto v = raw.edge_value(n.operands[1]); v && (v->lo > 0 || v->hi < 0))
          add({Candidate::reciprocal, n.operands[1].node, n.operands[1].conversion, {},
               ConstantEnclosure::outward(Q(1) / v->hi, Q(1) / v->lo), {}});
      if ((n.name == "Exp" || n.name == "Exp2") && n.operands.size() == 1 && n.operands[0].conversion.empty()) {
        Q c = 1;
        unsigned others = 0;
        if (!raw.coefficient(n.operands[0].node, c, others, 0) || !others || c == 0) continue;
        const auto l2 = ConstantEnclosure::ln2();
        const bool natural = n.name == "Exp";
        // natural: c / ln 2; binary: c ln 2 (ln 2 in [l, h], 0 < l).
        Enclosure e = natural ? (c > 0 ? Enclosure{c / l2.hi, c / l2.lo} : Enclosure{c / l2.lo, c / l2.hi})
                              : (c > 0 ? Enclosure{c * l2.lo, c * l2.hi} : Enclosure{c * l2.hi, c * l2.lo});
        add({natural ? Candidate::natural_exponent : Candidate::binary_exponent, invalid, {}, c,
             ConstantEnclosure::outward(e.lo, e.hi), {}});
      }
    }
    return t;
  }

private:
  // Exact enclosures of raw constant subexpressions, without the Arena. O(1) memoized per node.
  class RawConstants {
  public:
    RawConstants(const Document &d, const J &inputs) : d_(d), inputs_(inputs) {}
    std::optional<Enclosure> value(Id i, unsigned depth = 0) {
      if (const auto it = memo_.find(i); it != memo_.end()) return it->second;
      auto r = compute(i, depth);
      memo_.emplace(i, r);
      return r;
    }
    std::optional<Enclosure> edge_value(const Edge &e, unsigned depth = 0) {
      auto v = value(e.node, depth);
      if (!v || e.conversion.empty()) return v;
      static const std::regex step(R"(^\s*(Convert|Bitcast)\s*([^()]*)\((\w+) -> (\w+)\)\s*$)");
      std::string rest = e.conversion;
      while (!rest.empty()) {
        const auto cut = rest.find(';');
        const std::string one = rest.substr(0, cut);
        rest = cut == std::string::npos ? std::string() : rest.substr(cut + 1);
        std::smatch m;
        if (!std::regex_match(one, m, step) || v->lo != v->hi) return std::nullopt;
        const std::string kind = m[1], attributes = m[2], src = m[3], dst = m[4];
        if (kind == "Bitcast") {
          const unsigned w = src == "b32" || src == "u32" || src == "s32" ? 32 : src == "b64" || src == "u64" || src == "s64" ? 64 : 0;
          if (!w || dst != (w == 32 ? "f32" : "f64") || v->lo.denominator() != 1) return std::nullopt;
          Z bits = v->lo.numerator();
          if (bits < 0) bits += pow2(w);
          if (bits < 0 || bits >= pow2(w)) return std::nullopt;
          const auto b = bits.convert_to<uint64_t>();
          const uint64_t exponent = w == 32 ? (b >> 23) & 0xff : (b >> 52) & 0x7ff;
          if (exponent == (w == 32 ? 0xffu : 0x7ffu)) return std::nullopt;  // infinity or NaN
          const Q q = ieee_value(b, w, w == 32 ? 23 : 52);
          v = Enclosure{q, q};
          continue;
        }
        // Convert: exact for a value of the destination format, whatever the rounding mode; no other attribute.
        if (attributes.find_first_not_of(" ") != std::string::npos &&
            attributes.find("rounding=") == std::string::npos) return std::nullopt;
        if (attributes.find("saturate") != std::string::npos || attributes.find("flush") != std::string::npos)
          return std::nullopt;
        if (const auto f = constant_conversion_format(dst)) {
          if (!constant_conversion_representable(v->lo, *f)) return std::nullopt;
        } else if (!floating(dst) && v->lo.denominator() == 1 && !dst.empty() &&
                   (dst[0] == 'u' || dst[0] == 's' || dst[0] == 'b')) {
          // An integer destination keeps an integer value it can hold (checked by width).
          const unsigned w = unsigned(std::stoul(dst.substr(1)));
          const Z z = v->lo.numerator();
          const bool sign = dst[0] == 's';
          if (sign ? (z < -pow2(w - 1) || z >= pow2(w - 1)) : (z < 0 || z >= pow2(w))) return std::nullopt;
        } else return std::nullopt;
      }
      return v;
    }
    // The product c of the constant factors of a Multiply / Negate tree at x and the count of its other
    // factors; false when a factor is a constant that is not exact.
    bool coefficient(Id x, Q &c, unsigned &others, unsigned depth) {
      if (depth > 32) return false;
      if (const auto v = value(x, depth); v) {
        if (v->lo != v->hi) return false;
        c *= v->lo;
        return true;
      }
      const auto &n = d_.nodes[x];
      if (n.kind == "Operation" && (n.name == "Multiply" || n.name == "Negate") && floating(n.type)) {
        if (n.name == "Negate") c = -c;
        for (const auto &e : n.operands) {
          if (!e.conversion.empty()) {
            const auto v = edge_value(e, depth + 1);
            if (!v) { ++others; continue; }
            if (v->lo != v->hi) return false;
            c *= v->lo;
            continue;
          }
          if (!coefficient(e.node, c, others, depth + 1)) return false;
        }
        return true;
      }
      ++others;
      return true;
    }

  private:
    const Document &d_;
    const J &inputs_;
    std::unordered_map<Id, std::optional<Enclosure>> memo_;
    static std::optional<Q> literal(const std::string &s, const std::string &t) {
      try {
        if (t == "f32" || t == "f64") {
          if (t == "f32") {
            float f = 0;
            const auto r = sentryward::equivalence::floatFromChars(s.data(), s.data() + s.size(), f);
            if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || !std::isfinite(f)) return std::nullopt;
            return ieee_value(std::bit_cast<uint32_t>(f), 32, 23);
          }
          double f = 0;
          const auto r = sentryward::equivalence::floatFromChars(s.data(), s.data() + s.size(), f);
          if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || !std::isfinite(f)) return std::nullopt;
          return ieee_value(std::bit_cast<uint64_t>(f), 64, 52);
        }
        if (floating(t)) return std::nullopt;  // f16 / bf16 spellings: not read here
        if (t.empty() || t == "pred") return std::nullopt;
        if (s.starts_with("0x") || s.starts_with("0X")) return Q(Z(s));
        const Q q = decimal(s);
        if (q.denominator() != 1) return std::nullopt;
        return q;
      } catch (...) {
        return std::nullopt;
      }
    }
    std::optional<Enclosure> compute(Id i, unsigned depth) {
      if (depth > 64 || i >= d_.nodes.size()) return std::nullopt;
      const auto &n = d_.nodes[i];
      if (n.kind == "Constant") {
        const auto q = literal(n.name, n.type);
        if (!q) return std::nullopt;
        return Enclosure{*q, *q};
      }
      if (n.kind == "InputParameter") {
        if (!inputs_.contains("parameter_constants") || !inputs_["parameter_constants"].contains(n.name)) return std::nullopt;
        const auto &c = inputs_["parameter_constants"][n.name];
        if (!c.contains("literal") || !c.contains("type") || !c["literal"].is_string() || !c["type"].is_string())
          return std::nullopt;
        const auto q = literal(c["literal"].get<std::string>(), c["type"].get<std::string>());
        if (!q) return std::nullopt;
        return Enclosure{*q, *q};
      }
      if (n.kind != "Operation" || !floating(n.type) || n.operands.empty()) return std::nullopt;
      std::vector<Enclosure> x;
      for (const auto &e : n.operands) {
        const auto v = edge_value(e, depth + 1);
        if (!v) return std::nullopt;
        x.push_back(*v);
      }
      const auto &op = n.name;
      if (op == "Add") {
        Enclosure s{Q(0), Q(0)};
        for (const auto &y : x) { s.lo += y.lo; s.hi += y.hi; }
        return ConstantEnclosure::outward(s.lo, s.hi);
      }
      if (op == "Subtract" && x.size() == 2) return ConstantEnclosure::outward(x[0].lo - x[1].hi, x[0].hi - x[1].lo);
      if (op == "Negate" && x.size() == 1) return Enclosure{-x[0].hi, -x[0].lo};
      if (op == "Multiply") {
        Enclosure p{Q(1), Q(1)};
        for (const auto &y : x) p = ConstantEnclosure::product_outward(p, y);
        return p;
      }
      if (op == "Fma" && x.size() == 3) {
        const auto p = ConstantEnclosure::product_outward(x[0], x[1]);
        return ConstantEnclosure::outward(p.lo + x[2].lo, p.hi + x[2].hi);
      }
      const auto inverse = [](const Enclosure &y) -> std::optional<Enclosure> {
        if (y.lo <= 0 && y.hi >= 0) return std::nullopt;
        return ConstantEnclosure::outward(Q(1) / y.hi, Q(1) / y.lo);
      };
      if (op == "Reciprocal" && x.size() == 1) return inverse(x[0]);
      if (op == "Divide" && x.size() == 2) {
        const auto r = inverse(x[1]);
        if (!r) return std::nullopt;
        return ConstantEnclosure::product_outward(x[0], *r);
      }
      if ((op == "Log" || op == "Log2" || op == "PtxLog2") && x.size() == 1)
        return ConstantEnclosure::logarithm(x[0], op != "Log");
      return std::nullopt;
    }
  };
};

} // namespace rg
