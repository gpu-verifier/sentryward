#pragma once
// The hardware value of a floating -> floating conversion of an exact constant (PTX cvt, ATen .to).
//
// Shared by the importer (Importer::edge_conversion: the comparison's Arena reading) and the counterexample
// probe's raw-document evaluator (counterexample_eval.hpp), so that both read a constant conversion alike.
//
// Formats: the IEEE binary formats f64, f32, f16 and bf16 (gradual underflow, infinities). Any other format, an
// unknown attribute or an ambiguous case keeps the caller's existing reading (`kept`).
//
// Semantics (PTX ISA, cvt, float-to-float; IEEE 754-2019 4.3 and 7.4):
//  - the operand must be a value of the source format (`unrepresentable` otherwise: an ideal-real constant that
//    is no source value is not the operand's hardware value, so its rounding would not be either);
//  - .ftz (flush_to_zero) applies to f32 operands and f32 results only: a subnormal f32 operand becomes a zero of
//    its sign before the conversion, a subnormal f32 result a zero of its sign after it;
//  - the operand is rounded once to the destination's precision with an unbounded exponent above and gradual
//    underflow below, in the conversion's own mode: rn (nearest, ties to even; also the default when the
//    conversion names no mode: PTX requires a mode on a narrowing, and ATen's float casts round to nearest even;
//    a widening is exact in every mode), rz, rm, rp, rna (nearest, ties away from zero);
//  - a rounded magnitude above the largest finite one overflows: rn and rna to the infinity of the sign, rz to
//    +-MAX, rm to -inf / +MAX, rp to +inf / -MAX; .satfinite (saturate_finite) to +-MAX;
//  - .sat (saturate) clamps the result to [0.0, 1.0] (an infinity to its end);
//  - a zero result of a negative operand is a negative zero, which the Arena's reals cannot hold: kept; with .ftz,
//    a result rounded up to the smallest normal magnitude from below it depends on when the hardware detects
//    tininess: kept.
// O(digits of the constant).
#include "core.hpp"
#include <optional>
#include <sstream>
#include <string>

namespace rg {

using ConstantConversionFormat = FloatFormat;

// The formats constant conversions fold: f64, f32, f16 and bf16 (float_format); nothing for other names.
inline std::optional<ConstantConversionFormat> constant_conversion_format(const std::string &t) {
  if (t == "f64" || t == "f32" || t == "f16" || t == "bf16") return float_format(t);
  return std::nullopt;
}

// Whether q is a finite value of format f: |q| <= MAX and q = m 2^z with |m| < 2^p and z at least the subnormal
// spacing exponent emin + 1 - p. O(digits).
inline bool constant_conversion_representable(const Q &q, const ConstantConversionFormat &f) {
  if (q == 0) return true;
  const Z n = boost::multiprecision::abs(q.numerator()), d = q.denominator();
  if ((d & (d - 1)) != 0 || Q(n, d) > largest_finite(f)) return false;
  const unsigned zeros = unsigned(boost::multiprecision::lsb(n));
  const long exponent = long(zeros) - long(boost::multiprecision::msb(d));
  return boost::multiprecision::msb(Z(n >> zeros)) + 1 <= f.precision &&
         exponent >= f.emin + 1 - long(f.precision);
}

struct ConstantConversion {
  enum Outcome { folded, unrepresentable, kept } outcome = kept;
  int infinity = 0;     // folded: +-1 for an infinite result, else 0
  Q value = Q(0);       // folded finite result
  std::string reason;   // kept / unrepresentable: why
};

// The conversion of the exact constant q from `src` to `dst` with the attributes of the edge's Convert step
// (the text between "Convert" and "(", e.g. " rounding=nearest-even flush_to_zero "). See the header comment.
inline ConstantConversion convert_floating_constant(const Q &q, const std::string &src, const std::string &dst,
                                                    const std::string &attributes) {
  ConstantConversion r;
  const auto from = constant_conversion_format(src), to = constant_conversion_format(dst);
  if (!from || !to) { r.reason = "format"; return r; }
  char mode = 0;
  bool ftz = false, sat = false, satfinite = false;
  std::istringstream words(attributes);
  for (std::string w; words >> w;) {
    char m = 0;
    if (w == "rounding=nearest-even") m = 'n';
    else if (w == "rounding=toward-zero" || w == "rounding=zero") m = 'z';
    else if (w == "rounding=toward-negative" || w == "rounding=negative-infinity") m = 'm';
    else if (w == "rounding=toward-positive" || w == "rounding=positive-infinity") m = 'p';
    else if (w == "rounding=ties-away") m = 'a';
    else if (w == "flush_to_zero") { ftz = true; continue; }
    else if (w == "saturate") { sat = true; continue; }
    else if (w == "saturate_finite") { satfinite = true; continue; }
    else { r.reason = "attribute " + w; return r; }
    if (mode) { r.reason = "two rounding modes"; return r; }
    mode = m;
  }
  if (!mode) mode = 'n';
  if (sat && satfinite) { r.reason = "two saturation modes"; return r; }
  if (!constant_conversion_representable(q, *from)) {
    r.outcome = ConstantConversion::unrepresentable;
    r.reason = "not a " + src + " value";
    return r;
  }
  const bool negative = q < 0;
  Q magnitude = negative ? -q : q;
  // .ftz on an f32 operand: a subnormal operand is a zero of its sign.
  if (ftz && src == "f32" && magnitude != 0 && magnitude < pow2_signed(from->emin)) magnitude = 0;
  // Rounding of the magnitude (the direction of rm / rp depends on the sign).
  Q rounded = round_magnitude_to_grid(magnitude, to->precision, to->emin, mode, negative);
  const Q largest = largest_finite(*to);
  int infinity = 0;
  if (rounded > largest) {
    if (satfinite) rounded = largest;
    else switch (mode) {
      case 'n': case 'a': infinity = 1; break;
      case 'z': rounded = largest; break;
      case 'm': if (negative) infinity = 1; else rounded = largest; break;
      case 'p': if (negative) rounded = largest; else infinity = 1; break;
    }
  }
  // .ftz on an f32 result: a subnormal result is a zero of its sign; a result rounded up to the smallest normal
  // from a subnormal magnitude is decided by the hardware's tininess detection (kept).
  if (ftz && dst == "f32" && !infinity) {
    const Q normal = pow2_signed(to->emin);
    if (rounded != 0 && rounded < normal) rounded = 0;
    else if (rounded == normal && magnitude < normal) { r.reason = "ftz tininess"; return r; }
  }
  if (!infinity && rounded == 0 && negative) { r.reason = "negative zero"; return r; }
  if (sat) {
    // [0.0, 1.0]; a negative result (or -inf) is 0, a result above one (or +inf) is 1.
    if (negative) { rounded = 0; infinity = 0; }
    else if (infinity || rounded > 1) { rounded = 1; infinity = 0; }
  }
  r.outcome = ConstantConversion::folded;
  r.infinity = infinity ? (negative ? -1 : 1) : 0;
  r.value = infinity ? Q(0) : (negative ? -rounded : rounded);
  return r;
}

}  // namespace rg
