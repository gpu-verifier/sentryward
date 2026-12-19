#pragma once
// Values of the counterexample probe (counterexample_probe.hpp): exact rationals, closed rational
// intervals with outward rounding, the two infinities, and "undefined". Every operation returns an
// enclosure of the exact extended-real result, or undefined when that result is undefined (inf - inf,
// 0 * inf, a division by zero, a logarithm of a nonpositive value) or not representable here.
#include "core.hpp"
#include <cfloat>
#include <cmath>
#include <memory>

namespace rg::cex {

inline unsigned zbits(const Z &z) {
  return z == 0 ? 0u : unsigned(boost::multiprecision::msb(boost::multiprecision::abs(z))) + 1;
}

// q rounded outward (down unless `up`) to a dyadic of about `mantissa` significant bits, when its
// numerator and denominator together exceed 2 * mantissa + 32 bits; else q itself. O(digits).
inline Q round_dyadic(const Q &q, bool up, unsigned mantissa = 128) {
  if (q == 0) return q;
  const Z &n = q.numerator(), &d = q.denominator();
  if (zbits(n) + zbits(d) <= 2 * mantissa + 32) return q;
  const long e = long(zbits(n)) - long(zbits(d));
  const long s = long(mantissa) - e;
  Z num = n, den = d;
  if (s >= 0) num <<= unsigned(s); else den <<= unsigned(-s);
  Z f = floorz(num, den);
  if (up && f * den != num) f += 1;
  return s >= 0 ? Q(f, pow2(unsigned(s))) : Q(Z(f * pow2(unsigned(-s))));
}

// A long double at or below q (`up`: at or above). `ok` is false when |q| is outside the long double
// exponent range used here (2^-16000 .. 2^16000; zero is fine). O(digits).
inline long double to_ld(const Q &q, bool up, bool &ok) {
  ok = true;
  if (q == 0) return 0.0L;
  const bool negative = q < 0;
  const Z n = boost::multiprecision::abs(q.numerator()), d = q.denominator();
  const bool magnitude_up = negative ? !up : up;
  const long e = long(zbits(n)) - long(zbits(d));
  if (e > 16000 || e < -16000) { ok = false; return 0.0L; }
  long s = 64 - e;
  Z num = n, den = d;
  if (s >= 0) num <<= unsigned(s); else den <<= unsigned(-s);
  Z f = floorz(num, den);
  if (magnitude_up && f * den != num) f += 1;
  while (zbits(f) > 64) {
    const bool odd = (f & 1) != 0;
    f >>= 1;
    s -= 1;
    if (magnitude_up && odd) f += 1;
  }
  const long double m = static_cast<long double>(f.convert_to<unsigned long long>());
  const long double r = ldexpl(m, int(-s));
  return negative ? -r : r;
}

// The exact rational value of a finite long double. O(1).
inline Q from_ld(long double x) {
  if (x == 0) return Q(0);
  int ex = 0;
  const long double m = frexpl(fabsl(x), &ex);
  const unsigned long long u = static_cast<unsigned long long>(ldexpl(m, 64));
  const Z z(u);
  const long shift = long(ex) - 64;
  Q q = shift >= 0 ? Q(Z(z << unsigned(shift))) : Q(z, pow2(unsigned(-shift)));
  return x < 0 ? -q : q;
}

struct Packed;
struct V {
  // Undef: not evaluable here (unknown). Nan: certainly undefined in the ideal-real model (0/0, inf - inf,
  // 0 * inf, a division by zero, the logarithm or square root of a negative value), NaN in IEEE terms.
  enum Kind : uint8_t { Undef, Num, PInf, NInf, Nan };
  Kind k = Undef;
  Q lo, hi;  // Num: the closed interval [lo, hi]; a point interval is an exact value
  // Value identity of an inexact Num (0: none): two 64-bit hashes of the operation and its operands' exact
  // values or identities (ArenaEval::ev). The same function of the same values is the same value, so two
  // enclosures with one identity are equal (e.g. exp(x_i) and exp(x_j) for equal inputs x_i = x_j).
  uint64_t o1 = 0, o2 = 0;
  bool same_origin(const V &b) const { return o1 && o1 == b.o1 && o2 == b.o2; }
  // An integer word whose bits are partly the encodings of floating values known only as enclosures (the
  // floating label's bit packing, RawEval): kind Undef for every other operation.
  std::shared_ptr<const Packed> packed;
  static V undef() { return {}; }
  // An exact value whose numerator and denominator together exceed 2048 bits (long chains of exact divisions,
  // e.g. an iterative solver) becomes its outward-rounded 128-bit enclosure: exact rational arithmetic would
  // otherwise grow without bound.
  static V num(const Q &q) {
    V v; v.k = Num;
    if (zbits(q.numerator()) + zbits(q.denominator()) > 2048) { v.lo = round_dyadic(q, false); v.hi = round_dyadic(q, true); }
    else { v.lo = q; v.hi = q; }
    return v;
  }
  static V range(const Q &l, const Q &h) {
    V v; v.k = Num; v.lo = round_dyadic(l, false); v.hi = round_dyadic(h, true);
    if (v.hi < v.lo) return undef();
    return v;
  }
  static V inf(int sign) { V v; v.k = sign > 0 ? PInf : NInf; return v; }
  static V nan() { V v; v.k = Nan; return v; }
  bool is_nan() const { return k == Nan; }
  static V boolean_unknown() { return range(Q(0), Q(1)); }
  bool defined() const { return k != Undef; }
  bool is_num() const { return k == Num; }
  bool exact() const { return k == Num && lo == hi; }
  bool infinite() const { return k == PInf || k == NInf; }
  J json() const {
    if (k == PInf) return "inf";
    if (k == NInf) return "-inf";
    if (k == Undef) return "unknown";
    if (k == Nan) return "undefined";
    if (lo == hi) return str(lo);
    return J::array({str(lo), str(hi)});
  }
};

// A packed word (RawEval, floating mode): `bits` are the known bits (zero under every field) of a `width`-bit
// word; each field holds the encoding of a floating value of `format` at bits [offset, offset + width).
struct PackedField {
  unsigned offset = 0, width = 0;
  std::string format;
  V value;
  // An unknown addend in [bias_lo, bias_hi] (below 2^16) on the bits of an f32 field at offset 0: the rounding bias of
  // a software f32 -> bf16 conversion ((bits + 0x7fff + lsb) >> 16). Only a following >> 16 may read it.
  Q bias_lo = 0, bias_hi = 0;
};
struct Packed {
  Z bits = 0;
  unsigned width = 0;
  std::vector<PackedField> fields;
};

inline V add(const V &a, const V &b) {
  if (!a.defined() || !b.defined()) return V::undef();
  if (a.is_nan() || b.is_nan()) return V::nan();
  if (a.infinite() || b.infinite()) {
    if (a.infinite() && b.infinite()) return a.k == b.k ? a : V::nan();
    return a.infinite() ? a : b;
  }
  if (a.exact() && b.exact()) return V::num(a.lo + b.lo);
  return V::range(a.lo + b.lo, a.hi + b.hi);
}

inline V scale(const Q &c, const V &a) {
  if (!a.defined() || a.is_nan()) return a;
  if (a.infinite()) return c > 0 ? a : c < 0 ? V::inf(a.k == V::PInf ? -1 : 1) : V::nan();
  if (a.exact()) return V::num(c * a.lo);
  return c >= 0 ? V::range(c * a.lo, c * a.hi) : V::range(c * a.hi, c * a.lo);
}

inline int sign_of(const V &a) {  // 1, -1, 0 when a is exactly 0, 2 when the sign is unknown
  if (a.k == V::PInf) return 1;
  if (a.k == V::NInf) return -1;
  if (a.lo > 0) return 1;
  if (a.hi < 0) return -1;
  if (a.exact()) return 0;
  return 2;
}

inline V mul(const V &a, const V &b) {
  if (!a.defined() || !b.defined()) return V::undef();
  if (a.is_nan() || b.is_nan()) return V::nan();
  if (a.infinite() || b.infinite()) {
    const int sa = sign_of(a), sb = sign_of(b);
    if (sa == 0 || sb == 0) return V::nan();
    if (sa == 2 || sb == 2) return V::undef();
    return V::inf(sa * sb);
  }
  if (a.exact() && b.exact()) return V::num(a.lo * b.lo);
  const std::array<Q, 4> c{a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
  return V::range(*std::min_element(c.begin(), c.end()), *std::max_element(c.begin(), c.end()));
}

inline V recip(const V &a) {
  if (a.is_nan()) return a;
  if (!a.is_num()) return V::undef();
  if (a.exact()) return a.lo == 0 ? V::nan() : V::num(Q(1) / a.lo);
  if (a.lo <= 0 && a.hi >= 0) return V::undef();
  return V::range(Q(1) / a.hi, Q(1) / a.lo);
}

inline V hull(const V &a, const V &b) {
  if (!a.defined() || !b.defined()) return V::undef();
  if (a.is_nan() || b.is_nan()) return a.is_nan() && b.is_nan() ? a : V::undef();
  if (a.infinite() || b.infinite()) return a.k == b.k ? a : V::undef();
  if ((a.exact() && b.exact() && a.lo == b.lo) || a.same_origin(b)) return a;
  return V::range(std::min(a.lo, b.lo), std::max(a.hi, b.hi));
}

inline V maximum(const V &a, const V &b) {
  if (!a.defined() || !b.defined() || a.is_nan() || b.is_nan()) return V::undef();
  if (a.k == V::PInf || b.k == V::PInf) return V::inf(1);
  if (a.k == V::NInf) return b;
  if (b.k == V::NInf) return a;
  if (a.exact() && b.exact()) return V::num(std::max(a.lo, b.lo));
  if (a.same_origin(b)) return a;
  if (a.lo >= b.hi) return a;
  if (b.lo >= a.hi) return b;
  return V::range(std::max(a.lo, b.lo), std::max(a.hi, b.hi));
}

// -1 / 0 / 1 when the order of a and b is certain, 2 otherwise (or undefined operands).
inline int order(const V &a, const V &b) {
  if (!a.defined() || !b.defined() || a.is_nan() || b.is_nan()) return 2;
  const auto rank = [](const V &v) { return v.k == V::NInf ? -1 : v.k == V::PInf ? 1 : 0; };
  if (rank(a) != rank(b)) return rank(a) < rank(b) ? -1 : 1;
  if (a.infinite()) return 0;
  if (a.same_origin(b)) return 0;
  if (a.hi < b.lo) return -1;
  if (a.lo > b.hi) return 1;
  if (a.exact() && b.exact()) return 0;
  return 2;
}

inline V compare(const std::string &p, const V &a, const V &b) {
  if (!a.defined() || !b.defined() || a.is_nan() || b.is_nan()) return V::undef();
  const int c = order(a, b);
  if (c == 2) {
    // ne / eq of disjoint values are decided above; an overlap leaves only lt/gt partly decided.
    if (p == "le" && a.is_num() && b.is_num() && a.hi <= b.lo) return V::num(1);
    if (p == "ge" && a.is_num() && b.is_num() && a.lo >= b.hi) return V::num(1);
    if (p == "lt" && a.is_num() && b.is_num() && a.lo >= b.hi) return V::num(0);
    if (p == "gt" && a.is_num() && b.is_num() && a.hi <= b.lo) return V::num(0);
    return V::boolean_unknown();
  }
  const bool r = p == "eq" ? c == 0 : p == "ne" ? c != 0 : p == "lt" ? c < 0 : p == "le" ? c <= 0
               : p == "gt" ? c > 0 : p == "ge" ? c >= 0 : false;
  if (p != "eq" && p != "ne" && p != "lt" && p != "le" && p != "gt" && p != "ge") return V::undef();
  return V::num(r ? 1 : 0);
}

// Truth of a condition value: 1 true, 0 false, 2 unknown, -1 undefined.
inline int truth(const V &c) {
  if (!c.defined() || c.is_nan()) return -1;
  if (c.infinite()) return 1;
  if (c.exact()) return c.lo != 0 ? 1 : 0;
  if (c.lo > 0 || c.hi < 0) return 1;
  return 2;
}

inline Z floor_q(const Q &q) { return floorq(q); }
inline Z ceil_q(const Q &q) { return -floorq(-q); }

inline V floor_v(const V &a) {
  if (!a.is_num()) return a.infinite() || a.is_nan() ? a : V::undef();
  const Z l = floor_q(a.lo), h = floor_q(a.hi);
  return l == h ? V::num(Q(l)) : V::range(Q(l), Q(h));
}

// Integer-valued exact value, or nothing.
inline std::optional<Z> integer(const V &a) {
  if (!a.exact() || a.lo.denominator() != 1) return std::nullopt;
  return a.lo.numerator();
}

// The relative widening of transcendental results computed in long double: far above glibc's
// long double function errors (a few ulps of 2^-64), far below any difference the probe certifies.
inline constexpr long double kWiden = 0x1p-50L;
inline constexpr long double kTiny = 0x1p-16400L;
// The largest |exponent| of an exactly represented power of two (exp2 of an integer, the scaled exp's 2^floor(t)).
inline const Z kScaledExponent = Z(1) << 22;

// [f(x_lo), f(x_hi)] for an increasing (decreasing: `decreasing`) function on a long double domain,
// widened outward. `ok` false when an endpoint leaves the representable range or f returns NaN.
template <class F>
inline V monotone(const V &a, F f, bool decreasing, std::optional<Q> floor_at = std::nullopt) {
  if (a.is_nan()) return a;
  if (!a.is_num()) return V::undef();
  bool ok1 = true, ok2 = true;
  const long double x0 = to_ld(a.lo, false, ok1), x1 = to_ld(a.hi, true, ok2);
  if (!ok1 || !ok2) return V::undef();
  long double y0 = f(decreasing ? x1 : x0), y1 = f(decreasing ? x0 : x1);
  if (std::isnan(y0) || std::isnan(y1) || std::isinf(y0) || std::isinf(y1)) return V::undef();
  y0 = y0 - fabsl(y0) * kWiden - kTiny;
  y1 = y1 + fabsl(y1) * kWiden + kTiny;
  Q lo = from_ld(y0), hi = from_ld(y1);
  if (floor_at && lo < *floor_at) lo = *floor_at;
  return V::range(lo, hi);
}

inline std::optional<Z> exact_sqrt(const Z &z) {
  if (z < 0) return std::nullopt;
  const Z r = boost::multiprecision::sqrt(z);
  return r * r == z ? std::optional<Z>(r) : std::nullopt;
}

inline V exp_v(const V &a, bool base2) {
  if (a.is_nan()) return a;
  if (a.k == V::NInf) return V::num(0);
  if (a.k == V::PInf) return V::inf(1);
  if (!a.is_num()) return V::undef();
  if (a.exact() && a.lo == 0) return V::num(1);
  if (base2) if (auto k = integer(a); k && boost::multiprecision::abs(*k) <= kScaledExponent) {
    const unsigned e = boost::multiprecision::abs(*k).convert_to<unsigned>();
    return V::num(*k >= 0 ? Q(pow2(e)) : Q(Z(1), pow2(e)));
  }
  // Scaled evaluation: an argument whose base-2 exponent leaves the long double range
  // (|t| > 16000, t = x for exp2, t = x log2(e) for exp; e.g. an unnormalized softmax reference exp2(scale q.k) at
  // scores near 10^6) is evaluated as 2^floor(t) * exp2(t - floor(t)): the power of two exact, the fraction's exp2
  // in [1, 2) outward-rounded (kWiden), both ends of the enclosure separately (exp is increasing). A ratio of such
  // values (softmax, attention) is then an exact quotient of dyadic enclosures. |t| up to 2^22: beyond, unknown.
  if (a.is_num()) {
    bool ok1 = true, ok2 = true;
    const long double x0 = to_ld(a.lo, false, ok1), x1 = to_ld(a.hi, true, ok2);
    if (ok1 && ok2) {
      // log2(e) and the product's long double rounding, both widened by 2^-58 relative (the argument's own enclosure
      // is outward already).
      const long double log2e = 1.442695040888963407359924681001892137L;
      const long double c = base2 ? 1.0L : log2e, widen = base2 ? 0.0L : 0x1p-58L;
      const auto end = [&](long double x, bool up) {
        long double t = x * c;
        t += (up ? 1 : -1) * fabsl(t) * widen;
        return t;
      };
      const long double t0 = end(x0, false), t1 = end(x1, true);
      const long double limit = 0x1p22L;
      if ((fabsl(t0) > 16000.0L || fabsl(t1) > 16000.0L) && fabsl(t0) <= limit && fabsl(t1) <= limit) {
        const auto scaled = [](long double t, bool up) {
          const long double k = floorl(t), f = t - k;  // exact: |t| <= 2^22 leaves 41 fraction bits of 64
          long double y = exp2l(f);
          y = up ? y + y * kWiden : y - y * kWiden;
          const long e = long(k);
          const Q p = pow2_signed(e);
          return from_ld(y) * p;
        };
        return V::range(scaled(t0, false), scaled(t1, true));
      }
    }
  }
  return monotone(a, [base2](long double x) { return base2 ? exp2l(x) : expl(x); }, false, Q(0));
}

inline V log_v(const V &a, bool base2) {
  if (a.k == V::PInf) return V::inf(1);
  if (a.is_nan() || a.k == V::NInf) return V::nan();
  if (a.is_num() && a.hi < 0) return V::nan();
  if (!a.is_num() || a.lo <= 0) return a.exact() && a.lo == 0 ? V::inf(-1) : V::undef();
  if (a.exact() && a.lo == 1) return V::num(0);
  if (base2 && a.exact()) {
    const Z &n = a.lo.numerator(), &d = a.lo.denominator();
    if (n > 0 && (n & (n - 1)) == 0 && d == 1) return V::num(Q(long(zbits(n)) - 1));
    if (n == 1 && (d & (d - 1)) == 0) return V::num(Q(-(long(zbits(d)) - 1)));
  }
  return monotone(a, [base2](long double x) { return base2 ? log2l(x) : logl(x); }, false);
}

inline V sqrt_v(const V &a, bool reciprocal) {
  if (a.is_nan() || a.k == V::NInf || (a.is_num() && a.hi < 0)) return V::nan();
  if (a.k == V::PInf) return reciprocal ? V::num(0) : V::inf(1);
  if (!a.is_num() || a.lo < 0) return V::undef();
  if (a.exact()) {
    const auto n = exact_sqrt(a.lo.numerator()), d = exact_sqrt(a.lo.denominator());
    if (n && d) {
      const Q r(*n, *d);
      if (!reciprocal) return V::num(r);
      if (r != 0) return V::num(Q(1) / r);
      return V::nan();
    }
  }
  if (reciprocal && a.lo == 0) return V::undef();
  return reciprocal ? monotone(a, [](long double x) { return 1.0L / sqrtl(x); }, true, Q(0))
                    : monotone(a, [](long double x) { return sqrtl(x); }, false, Q(0));
}

inline V tanh_v(const V &a) {
  if (a.is_nan()) return a;
  if (a.k == V::PInf) return V::num(1);
  if (a.k == V::NInf) return V::num(-1);
  if (a.exact() && a.lo == 0) return V::num(0);
  V r = monotone(a, [](long double x) { return tanhl(x); }, false);
  if (r.is_num()) r = V::range(std::max(r.lo, Q(-1)), std::min(r.hi, Q(1)));
  return r;
}

inline V erf_v(const V &a) {
  if (a.is_nan()) return a;
  if (a.k == V::PInf) return V::num(1);
  if (a.k == V::NInf) return V::num(-1);
  if (a.exact() && a.lo == 0) return V::num(0);
  V r = monotone(a, [](long double x) { return erfl(x); }, false);
  if (r.is_num()) r = V::range(std::max(r.lo, Q(-1)), std::min(r.hi, Q(1)));
  return r;
}

inline V asin_v(const V &a) {
  if (a.is_nan() || (a.exact() && (a.lo < -1 || a.lo > 1))) return V::nan();
  if (!a.is_num() || a.lo < -1 || a.hi > 1) return V::undef();
  if (a.exact() && a.lo == 0) return V::num(0);
  return monotone(a, [](long double x) { return asinl(x); }, false);
}

// sin / cos on an interval: the endpoint values, plus +-1 when an extremum lies inside. The extrema
// test uses long double pi with a generous margin, so a near miss widens to [-1, 1].
inline V trig_v(const V &a, bool cosine) {
  if (a.is_nan() || a.infinite()) return V::nan();
  if (!a.is_num()) return V::undef();
  if (a.exact() && a.lo == 0) return V::num(cosine ? 1 : 0);
  bool ok1 = true, ok2 = true;
  const long double x0 = to_ld(a.lo, false, ok1), x1 = to_ld(a.hi, true, ok2);
  if (!ok1 || !ok2 || fabsl(x0) > 1e6L || fabsl(x1) > 1e6L) return V::undef();
  if (x1 - x0 > 6.0L) return V::range(Q(-1), Q(1));
  const long double pi = 3.141592653589793238462643383279502884L;
  const auto f = [cosine](long double x) { return cosine ? cosl(x) : sinl(x); };
  long double lo = std::min(f(x0), f(x1)), hi = std::max(f(x0), f(x1));
  // Extrema of sin at pi/2 + k pi (cos at k pi): any such point within [x0 - eps, x1 + eps].
  const long double shift = cosine ? 0.0L : pi / 2;
  const long double eps = 1e-12L;
  for (long double k = floorl((x0 - shift) / pi) - 1; k <= ceill((x1 - shift) / pi) + 1; k += 1) {
    const long double p = shift + k * pi;
    if (p >= x0 - eps && p <= x1 + eps) { lo = std::min(lo, f(p)); hi = std::max(hi, f(p)); }
  }
  lo = lo - fabsl(lo) * kWiden - 1e-15L;
  hi = hi + fabsl(hi) * kWiden + 1e-15L;
  return V::range(std::max(from_ld(lo), Q(-1)), std::min(from_ld(hi), Q(1)));
}

inline V power_v(const V &base, const V &exponent) {
  if (base.is_nan() || exponent.is_nan()) return V::nan();
  if (!base.is_num() || !exponent.is_num()) return V::undef();
  if (auto k = integer(exponent); k && base.exact() && boost::multiprecision::abs(*k) <= 64) {
    if (base.lo == 0 && *k <= 0) return V::undef();
    Q r(1);
    const unsigned e = boost::multiprecision::abs(*k).convert_to<unsigned>();
    for (unsigned i = 0; i < e; ++i) r *= base.lo;
    return V::num(*k >= 0 ? r : Q(1) / r);
  }
  if (base.lo <= 0) return V::undef();
  return exp_v(mul(log_v(base, false), exponent), false);
}

// Outward rounding of a nonnegative rational to a binary grid of `precision` significant bits with
// smallest normal exponent `emin` (spacing 2^(e + 1 - precision) at exponent e >= emin, the subnormal
// spacing below). Exact rational arithmetic. O(digits).
inline Q grid_round(const Q &q, unsigned precision, long emin, bool up) {
  if (q == 0) return q;
  const bool negative = q < 0;
  const Q m = negative ? -q : q;
  const bool magnitude_up = negative ? !up : up;
  const Q r = round_magnitude_to_grid(m, precision, emin, magnitude_up ? 'p' : 'z', false);
  return negative ? -r : r;
}


// One rounding of an exact rational to the binary grid of `precision` bits (smallest normal exponent `emin`) in
// the IEEE direction `mode`: 'n' nearest-even, 'a' nearest ties away, 'z' toward zero, 'm' toward -inf, 'p'
// toward +inf. Each is monotone in q, so rounding the two ends of an enclosure in the
// mode encloses the rounded values. Exact rational arithmetic. O(digits).
inline Q grid_round_mode(const Q &q, unsigned precision, long emin, char mode) {
  const Q down = grid_round(q, precision, emin, false), up = grid_round(q, precision, emin, true);
  if (down == up) return down;
  switch (mode) {
    case 'm': return down;
    case 'p': return up;
    case 'z': return q > 0 ? down : up;
    default: break;
  }
  const Q below = q - down, above = up - q;
  if (below < above) return down;
  if (above < below) return up;
  if (mode == 'a') return q > 0 ? up : down;
  // A tie: the neighbour whose last significand bit is zero. `down` is a whole multiple of the spacing of its own
  // binade (the larger neighbour may start the next binade, whose significand is then even).
  const Q m = down < 0 ? -down : down;
  if (m == 0) return down;  // the tie between zero and the smallest subnormal: zero is even
  const Z k = floorq(m / grid_spacing(m, precision, emin));
  return (k % 2 == 0) ? down : up;
}

// The IEEE rounding direction an operation or conversion states explicitly (its "rounding=..." attribute), or 0.
inline char explicit_rounding(const std::string &attributes) {
  if (attributes.find("rounding=nearest-even") != std::string::npos) return 'n';
  if (attributes.find("rounding=ties-away") != std::string::npos) return 'a';
  if (attributes.find("rounding=toward-zero") != std::string::npos || attributes.find("rounding=zero") != std::string::npos) return 'z';
  if (attributes.find("rounding=toward-negative") != std::string::npos || attributes.find("rounding=negative-infinity") != std::string::npos) return 'm';
  if (attributes.find("rounding=toward-positive") != std::string::npos || attributes.find("rounding=positive-infinity") != std::string::npos) return 'p';
  return 0;
}

}  // namespace rg::cex
