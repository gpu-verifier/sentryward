#pragma once
// Concrete inputs of the counterexample probe: a deterministic function from (mode, input, element
// coordinates) to the element's stored bits, never materialized. Validity by construction: floating
// elements are finite nonzero-or-zero values of their storage type, integer elements lie in their
// declared range (contract bounds, storage range), an injective input is a bijection into its range,
// fixed inputs keep their declared values. O(rank) per element.
#include "counterexample_values.hpp"
#include "equivalence_context.hpp"

namespace rg::cex {

using Format = FloatFormat;  // float_format, largest_finite (core.hpp)
inline unsigned type_width(const std::string &t) {
  if (auto f = float_format(t)) return f->width;
  if (t == "pred") return 1;
  size_t i = 0;
  while (i < t.size() && !std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
  return i < t.size() ? unsigned(std::stoul(t.substr(i))) : 0u;
}
inline bool integer_type(const std::string &t) {
  return !t.empty() && (t[0] == 's' || t[0] == 'u' || (t[0] == 'b' && t != "bf16")) && type_width(t) > 0;
}

// The exact value of IEEE-style bits in a format; nullopt for NaN or infinity.
inline std::optional<Q> decode_float(const Z &bits, const Format &f) {
  const unsigned w = f.width, fraction = f.precision - 1;
  const uint64_t b = bits.convert_to<uint64_t>();
  const unsigned exponent_bits = w - 1 - fraction;
  const uint64_t emask = (uint64_t(1) << exponent_bits) - 1, fmask = (uint64_t(1) << fraction) - 1;
  const uint64_t e = (b >> fraction) & emask, m = b & fmask;
  if (f.width == 8 && f.precision == 4) { if (e == emask && m == fmask) return std::nullopt; }
  else if (e == emask) return std::nullopt;
  return ieee_value(b, w, fraction);
}

// The bits of an exactly representable finite value (nullopt otherwise; zero encodes as +0).
inline std::optional<Z> encode_float(const Q &v, const Format &f) {
  const unsigned fraction = f.precision - 1;
  if (v == 0) return Z(0);
  const bool negative = v < 0;
  const Q m = negative ? -v : v;
  if (m > largest_finite(f)) return std::nullopt;
  const long e = binade(m);
  const long bias = f.emax;  // IEEE bias = emax (e4m3: 7, its emax 8 keeps the S.1111.xxx codes)
  const long ibias = (f.width == 8 && f.precision == 4) ? 7 : bias;
  Z field, mantissa;
  if (e < f.emin) {  // subnormal
    const Q scaled = m / pow2_signed(f.emin + 1 - long(f.precision));
    if (scaled.denominator() != 1) return std::nullopt;
    field = 0; mantissa = scaled.numerator();
  } else {
    const Q scaled = m / pow2_signed(e + 1 - long(f.precision));
    if (scaled.denominator() != 1) return std::nullopt;
    field = Z(e + ibias); mantissa = scaled.numerator() - pow2(fraction);
  }
  Z bits = (field << fraction) | mantissa;
  if (negative) bits |= pow2(f.width - 1);
  return bits;
}

inline uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
inline uint64_t hash_string(const std::string &s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ULL;
  return mix64(h);
}

// One input mode: how every element of every input is drawn.
struct Mode {
  enum Kind { RandomUnit, RandomWide, Near, Sqrt, Collision, DotTarget, Beyond, Gap, Past, OneHot, Constant, Dominant } kind = RandomUnit;
  uint64_t seed = 1;
  Q constant = Q(0);  // Near / Sqrt / Collision / DotTarget
  // DotTarget: a guard c = sum_d A[.., d, ..] B[.., d, ..] (a Sum fold of a product of two input reads indexed by the
  // fold's binder) is met exactly for every instance of the other coordinates: A along `a_axis` holds the binary
  // digits 2^k of |c| (one per element, then zeros), B along `b_axis` holds sign(c) (then zeros); every other
  // coordinate repeats the same values. Other inputs are drawn as RandomUnit.
  // Past: the anchor is the constant times this factor (> 1), e.g. 1 + 2^-15, 1.5, 2.
  Q factor = Q(1);
  std::string a_input, b_input;
  size_t a_axis = 0, b_axis = 0;
  std::vector<Q> a_digits, b_digits;
  // OneHot: the integer input `a_input`, read by the roots only as a predicate (compared
  // with 0, e.g. a key mask), holds 1 where coordinate `a_axis` modulo `period` equals `position` and 0 elsewhere:
  // one kept element per period of its reduction axis (the period is the axis's extent or a power-of-two part of
  // it), so the other blocks of each period are wholly masked. Other inputs: RandomUnit.
  Z position = 0, period = 0;
  // Nonempty: the mode's pattern applies to this input only; every other input is drawn as RandomUnit (e.g. a bias
  // past a blanking value while the logits stay ordinary).
  std::string only_input;
  // Constant: every value positive (else a sign drawn per input).
  bool positive = false;
  // Dominant: every floating input with an entry here holds `constant` (a magnitude from
  // the guard constants) at one position of that axis (its outermost reduction axis) and 0 elsewhere: each reduction
  // line has exactly one large element. `where`: 0 the first position, 1 the last, 2 the middle. A floating input
  // without an entry (no reduction axis) holds `constant` everywhere; integer inputs are drawn as RandomUnit.
  std::map<std::string, size_t> dominant_axes;
  int where = 0;
  std::string name() const {
    std::string base = base_name();
    if (!only_input.empty()) base += " on " + only_input;
    return base;
  }
  std::string base_name() const {
    switch (kind) {
      case OneHot: return "one_hot(" + a_input + "[axis " + std::to_string(a_axis) + "] mod " + period.str() + " = " +
                          position.str() + ")";
      case Constant: return std::string(positive ? "constant_positive/" : "constant/") + std::to_string(seed);
      case Dominant: {
        std::string axes;
        for (const auto &[input, axis] : dominant_axes) axes += (axes.empty() ? "" : ", ") + input + "[axis " + std::to_string(axis) + "]";
        return "dominant(" + str(constant) + " at " + (where == 0 ? "first" : where == 1 ? "last" : "middle") + " of " + axes + ")";
      }
      case RandomUnit: return "random_unit/" + std::to_string(seed);
      case RandomWide: return "random_wide/" + std::to_string(seed);
      case Near: return "boundary_near(" + str(constant) + ")";
      case Sqrt: return "boundary_sqrt(" + str(constant) + ")";
      case Collision: return "boundary_collision(" + str(constant) + ")";
      case Beyond: return "boundary_beyond(" + str(constant) + ")";
      case Gap: return "boundary_gap(" + str(constant) + ")/" + std::to_string(seed);
      case Past: return "boundary_past(" + str(constant) + " x " + str(factor) + ")";
      case DotTarget: return "boundary_dot_target(" + str(constant) + "; " + a_input + "[axis " + std::to_string(a_axis) +
                             "] x " + b_input + "[axis " + std::to_string(b_axis) + "])";
    }
    return "?";
  }
};

struct Layout { Z source_offset = 0, element_bytes = 0, target_offset = 0; std::vector<Z> shape, source_strides, target_strides; };

class InputModel {
public:
  struct Input {
    std::string name, storage;  // storage: element type, "" until known
    Z element_bytes = 0, count = 1;
    std::vector<Z> shape;
    std::optional<std::pair<Q, Q>> range;  // contract range of its integer storage type
    bool injective = false, unsupported_contract = false;
  };
  // `injective`: the comparison's InputContract::injective (objects whose elements are pairwise distinct); it is
  // not part of the prepared context, which holds the contract's element ranges only.
  InputModel(const J &mapping, const PreparedContext *context,
             const std::set<std::pair<std::string, std::string>> *injective = nullptr) : context_(context) {
    static const std::map<std::string, std::string> dtypes{
        {"float32", "f32"}, {"float16", "f16"}, {"bfloat16", "bf16"}, {"float64", "f64"},
        {"float8_e4m3fn", "e4m3"}, {"float8_e5m2", "e5m2"}, {"uint8", "u8"}, {"int8", "s8"},
        {"int16", "s16"}, {"int32", "s32"}, {"int64", "s64"}, {"bool", "pred"}};
    for (const char *side : {"left_inputs", "right_inputs"}) {
      if (!mapping.contains(side)) continue;
      const auto &m = mapping.at(side);
      if (!m.contains("layouts")) continue;
      for (auto it = m["layouts"].begin(); it != m["layouts"].end(); ++it) {
        const std::string raw = it.key();
        const std::string shared = m.contains("allocations") && m["allocations"].contains(raw)
                                       ? m["allocations"][raw].get<std::string>() : raw;
        const auto &l = it.value();
        Layout layout;
        layout.source_offset = jq(l.value("source_offset", J(0))).numerator();
        layout.element_bytes = jq(l.at("element_bytes")).numerator();
        for (const auto &x : l.at("shape")) layout.shape.push_back(jq(x).numerator());
        for (const auto &x : l.at("source_strides_bytes")) layout.source_strides.push_back(jq(x).numerator());
        layout.target_offset = jq(l.value("target_offset", J(0))).numerator();
        for (const auto &x : l.value("target_strides_bytes", l.at("source_strides_bytes"))) layout.target_strides.push_back(jq(x).numerator());
        auto &input = inputs_[shared];
        input.name = shared;
        input.element_bytes = layout.element_bytes;
        input.shape = layout.shape;
        input.count = 1;
        for (const auto &n : layout.shape) input.count *= n;
        const std::string key = std::string(side[0] == 'l' ? "left" : "right") + "\n" + raw;
        layouts_[key] = {shared, layout};
        raws_[raw].push_back(key);
      }
    }
    if (mapping.contains("reference") && mapping["reference"].contains("arguments"))
      for (const auto &argument : mapping["reference"]["arguments"]) {
        if (!argument.contains("allocation") || !argument.contains("dtype")) continue;
        const std::string raw = argument["allocation"].get<std::string>();
        const auto &m = mapping.at("left_inputs");
        const std::string shared = m.contains("allocations") && m["allocations"].contains(raw)
                                       ? m["allocations"][raw].get<std::string>() : raw;
        const auto found = dtypes.find(argument["dtype"].get<std::string>());
        if (found != dtypes.end() && inputs_.contains(shared)) inputs_[shared].storage = found->second;
      }
    if (context) {
      for (const auto &[key, rule] : context->contract.rules) {
        auto it = inputs_.find(rule.object);
        if (it == inputs_.end()) continue;
        if (!rule.region.whole()) { it->second.unsupported_contract = true; continue; }
        if (rule.range) it->second.range = rule.range;
        else if (rule.lower || rule.upper)
          it->second.range = std::pair(rule.lower.value_or(Q(-pow2(80))), rule.upper.value_or(Q(pow2(80))));
      }
      for (const auto &[object, type] : context->contract.injective)
        if (auto it = inputs_.find(object); it != inputs_.end()) it->second.injective = true;
      if (injective)
        for (const auto &[object, type] : *injective)
          if (auto it = inputs_.find(object); it != inputs_.end()) it->second.injective = true;
      for (const auto &f : context->fixed_inputs) fixed_[{f.input, f.coordinates}] = f.value;
    }
  }
  Input *input(const std::string &shared) {
    auto it = inputs_.find(shared);
    return it == inputs_.end() ? nullptr : &it->second;
  }
  // Explicit element values that replace the mode's draw (a repaired witness input, counterexample_probe.hpp
  // repair): (shared input, coordinates) -> stored bits, each drawn by this model for that element (so valid by
  // construction). Never a fixed element or an element of an injective input (overridable).
  std::map<std::pair<std::string, std::vector<Z>>, Z> overrides;
  // When set, every element read through bits() is recorded (the elements one evaluation depends on).
  std::map<std::pair<std::string, std::vector<Z>>, Z> *log = nullptr;
  // Whether an element may be redrawn: a drawn (not fixed) element of an input that is not injective and whose
  // contract is supported.
  bool overridable(const std::string &shared, const std::vector<Z> &coords) const {
    const auto it = inputs_.find(shared);
    if (it == inputs_.end() || it->second.injective || it->second.unsupported_contract) return false;
    return !fixed_.contains({shared, coords});
  }
  const std::map<std::string, Input> &inputs() const { return inputs_; }
  // The (shared input, layout) of a raw allocation name of one side ("left" / "right").
  std::optional<std::pair<std::string, Layout>> side_layout(const std::string &side, const std::string &raw) const {
    auto it = layouts_.find(side + "\n" + raw);
    if (it == layouts_.end()) return std::nullopt;
    return it->second;
  }
  // The canonical (target) layout of a shared input, as a layout to locate canonical byte addresses in (the
  // importer's unresolved typed reads, interpretation "byte-address:", address = canonical byte offset).
  std::optional<Layout> canonical_layout(const std::string &shared) const {
    for (const auto &[key, entry] : layouts_)
      if (entry.first == shared) {
        Layout l = entry.second;
        l.source_offset = l.target_offset;
        l.source_strides = l.target_strides;
        return l;
      }
    return std::nullopt;
  }
  // The (shared input, layout) of a raw allocation name, when it names one input with one layout.
  std::optional<std::pair<std::string, Layout>> raw_layout(const std::string &raw) const {
    auto it = raws_.find(raw);
    if (it == raws_.end() || it->second.empty()) return std::nullopt;
    const auto &first = layouts_.at(it->second.front());
    for (const auto &key : it->second) {
      const auto &other = layouts_.at(key);
      if (other.first != first.first || other.second.source_offset != first.second.source_offset ||
          other.second.source_strides != first.second.source_strides)
        return std::nullopt;
    }
    return first;
  }
  // The element coordinates and the byte inside the element of raw byte offset `address` through
  // `layout` (greedy digits, largest stride first; nullopt unless they reconstruct the offset and lie
  // inside the shape).
  static std::optional<std::pair<std::vector<Z>, unsigned>> locate(const Layout &layout, const Z &address) {
    Z off = address - layout.source_offset;
    if (off < 0) return std::nullopt;
    std::vector<size_t> order(layout.shape.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return layout.source_strides[x] > layout.source_strides[y]; });
    std::vector<Z> coords(layout.shape.size(), Z(0));
    Z rest = off;
    for (size_t j : order) {
      if (layout.shape[j] <= 1 || layout.source_strides[j] <= 0) continue;
      const Z c = rest / layout.source_strides[j];
      if (c >= layout.shape[j]) return std::nullopt;
      coords[j] = c;
      rest -= c * layout.source_strides[j];
    }
    if (rest < 0 || rest >= layout.element_bytes) return std::nullopt;
    return std::pair(coords, rest.convert_to<unsigned>());
  }
  // The stored bits of one element under a mode, or nullopt (the element cannot be drawn validly:
  // unknown storage, unsupported contract, too small an injective range). `interpretation` is the
  // reader's type, used for the storage of an input whose reference dtype is unknown.
  std::optional<Z> bits(const Mode &mode, const std::string &shared, const std::vector<Z> &coords,
                        const std::string &interpretation) {
    auto result = draw(mode, shared, coords, interpretation);
    if (result && !overrides.empty())
      if (const auto it = overrides.find({shared, coords}); it != overrides.end()) result = it->second;
    if (result && log) (*log)[{shared, coords}] = *result;
    return result;
  }
  // The mode's own draw of one element (no override, not logged).
  std::optional<Z> draw(const Mode &mode, const std::string &shared, const std::vector<Z> &coords,
                        const std::string &interpretation) {
    Input *in = input(shared);
    if (!in || in->unsupported_contract || coords.size() != in->shape.size()) return std::nullopt;
    Z linear = 0;
    for (size_t j = 0; j < coords.size(); ++j) {
      if (coords[j] < 0 || coords[j] >= in->shape[j]) return std::nullopt;
      linear = linear * in->shape[j] + coords[j];
    }
    const unsigned width = unsigned(in->element_bytes.convert_to<unsigned>() * 8);
    if (auto it = fixed_.find({shared, coords}); it != fixed_.end()) {
      const Q &v = it->second;
      if (v.denominator() != 1) return std::nullopt;
      return Z(modz(v.numerator(), pow2(width)));
    }
    if (in->storage.empty()) {
      if (type_width(interpretation) != width && interpretation != "pred") return std::nullopt;
      in->storage = interpretation;
    }
    const std::string &t = in->storage;
    if ((!mode.only_input.empty() && shared != mode.only_input && mode.kind != Mode::Constant) ||
        (mode.kind == Mode::OneHot && shared != mode.a_input)) {
      // Inputs outside a restricted mode's pattern: drawn as RandomUnit under the mode's seed.
      Mode unit;
      unit.kind = Mode::RandomUnit; unit.seed = mode.seed;
      return draw(unit, shared, coords, interpretation);
    }
    if (mode.kind == Mode::OneHot) {
      // 1 on the chosen hyperplane, 0 elsewhere; both values must lie in the input's declared range.
      if (in->injective || mode.a_axis >= coords.size()) return std::nullopt;
      if (mode.period <= 0) return std::nullopt;
      const Z value = coords[mode.a_axis] % mode.period == mode.position ? 1 : 0;
      if (t == "pred") return value;
      if (!integer_type(t) || type_width(t) != width) return std::nullopt;
      if (in->range && (in->range->first > 0 || in->range->second < 1)) return std::nullopt;
      return value;
    }
    // Constant: every element of a floating input holds one value, +-2^-e with e in
    // [0, 4] drawn per input (positive with `positive`); with `only_input`, that input holds +-2^-24 (constant tensors keep structured
    // computations, e.g. an iterative solver on a rank-one system, exact and small; one tiny input lets an additive
    // safeguard constant, an eps in a step size, dominate). The draw depends on the seed and the input only. Integer
    // inputs are drawn as RandomUnit.
    const bool constant = mode.kind == Mode::Constant && float_format(t);
    uint64_t state = mix64(mode.seed * 0x2545F4914F6CDD1DULL ^ hash_string(shared) ^
                           mix64((constant ? Z(0) : linear).convert_to<uint64_t>() + 0x632BE59BD9B4E019ULL));
    const auto next = [&state] { state = mix64(state); return state; };
    if (t == "pred") return Z(next() & 1);
    if (auto f = float_format(t)) {
      if (f->width != width) return std::nullopt;
      if (mode.kind == Mode::DotTarget && (shared == mode.a_input || shared == mode.b_input)) {
        const bool a = shared == mode.a_input;
        const size_t axis = a ? mode.a_axis : mode.b_axis;
        const auto &digits = a ? mode.a_digits : mode.b_digits;
        if (axis >= coords.size()) return std::nullopt;
        const Q v = coords[axis] < Z(digits.size()) ? digits[coords[axis].convert_to<size_t>()] : Q(0);
        return encode_float(v, *f);
      }
      if (mode.kind == Mode::Dominant) {
        const auto it = mode.dominant_axes.find(shared);
        if (it == mode.dominant_axes.end()) return encode_float(mode.constant, *f);
        if (it->second >= coords.size()) return std::nullopt;
        const Z n = in->shape[it->second];
        const Z at = mode.where == 0 ? Z(0) : mode.where == 1 ? Z(n - 1) : Z(n / 2);
        return encode_float(coords[it->second] == at ? mode.constant : Q(0), *f);
      }
      if (mode.kind == Mode::Constant) {
        const bool negative = (next() & 1) && !mode.positive;
        const unsigned e = shared == mode.only_input ? 24u : unsigned(next() % 5);
        const Q v = Q(Z(1), pow2(e));
        return encode_float(negative ? -v : v, *f);
      }
      Mode unit = mode;
      if (mode.kind == Mode::DotTarget) unit.kind = Mode::RandomUnit;
      const auto v = draw_float(unit, *f, next);
      if (!v) return std::nullopt;
      return encode_float(*v, *f);
    }
    if (!integer_type(t) || type_width(t) != width) return std::nullopt;
    const bool is_signed = t[0] == 's';
    Q lo = is_signed ? -Q(pow2(width - 1)) : Q(0), hi = is_signed ? Q(pow2(width - 1) - 1) : Q(pow2(width) - 1);
    if (in->range) { lo = std::max(lo, in->range->first); hi = std::min(hi, in->range->second); }
    const Z l = ceil_q(lo), h = floor_q(hi);
    if (l > h) return std::nullopt;
    Z value;
    if (in->injective) {
      if (h - l + 1 < in->count) return std::nullopt;
      const Z n = in->count;
      Z a = Z(mix64(mode.seed) | 1) % n;
      while (a == 0 || boost::multiprecision::gcd(a, n) != 1) a += 1;
      const Z b = Z(mix64(mode.seed + 7)) % n;
      value = l + (a * linear + b) % n;
    } else {
      Z span = h - l + 1;
      Z base = l;
      if (span > Z(1) << 20) {
        // Small magnitudes: [-16, 16] clipped, else the lowest 17 values.
        const Z sl = std::max(l, Z(-16)), sh = std::min(h, Z(16));
        if (sl <= sh) { base = sl; span = sh - sl + 1; }
        else span = 17;
      }
      value = base + Z(next()) % span;
    }
    return Z(modz(value, pow2(width)));
  }

private:
  template <class Next>
  static std::optional<Q> draw_float(const Mode &mode, const Format &f, Next &next) {
    const auto uniform = [&](long lo, long hi) { return lo + long(next() % uint64_t(hi - lo + 1)); };
    const bool negative = next() & 1;
    const auto random_mantissa = [&](long e) {
      const Z m = pow2(f.precision - 1) + Z(next() & ((uint64_t(1) << std::min(f.precision - 1, 62u)) - 1));
      return Q(m) * pow2_signed(e + 1 - long(f.precision));
    };
    const auto clamp_e = [&](long e) { return std::max(f.emin, std::min(f.emax - 1, e)); };
    Q v;
    switch (mode.kind) {
      case Mode::RandomUnit:
      case Mode::OneHot:
      case Mode::Dominant:
      case Mode::DotTarget: v = random_mantissa(clamp_e(uniform(-3, 1))); break;
      case Mode::Constant: v = pow2_signed(-long(next() % 5)); break;  // drawn in draw(); kept for completeness
      case Mode::RandomWide: v = random_mantissa(clamp_e(uniform(-24, 24))); break;
      case Mode::Near:
      case Mode::Sqrt: {
        const Q c = mode.constant < 0 ? -mode.constant : mode.constant;
        if (c == 0) return std::nullopt;
        long e = long(zbits(c.numerator())) - long(zbits(c.denominator()));
        if (mode.kind == Mode::Sqrt) e = e / 2;
        v = random_mantissa(clamp_e(e + uniform(-2, 2)));
        break;
      }
      case Mode::Beyond: {
        // Every element on the far side of the constant, with its sign: |v| in [|c|, 2|c|) (e.g. every score below
        // a blanking value, every logit above a threshold).
        const Q c = mode.constant < 0 ? -mode.constant : mode.constant;
        if (c == 0 || c * 2 > largest_finite(f)) return std::nullopt;
        const Q top = grid_round(c, f.precision, f.emin, true);
        v = grid_round(top + top * Q(Z(next() & 0xffffff), Z(1) << 24), f.precision, f.emin, false);
        if (v < top) v = top;
        return mode.constant < 0 ? -v : v;
      }
      case Mode::Gap: {
        // The saturation window: a clamp constant c inside the storage format's finite range
        // leaves the values in (|c|, largest finite] that saturate. Every element is one of them, either sign:
        // the largest finite value, the first value above |c|, the first value above |c| (1 + 2^-8) (a split
        // hi + 2^-8 mid whose second part saturates too), or a uniform grid value in the window. A format without
        // such a window draws as random_unit.
        const Q c = mode.constant < 0 ? -mode.constant : mode.constant;
        const Q largest = largest_finite(f);
        if (c == 0 || c >= largest) {
          v = random_mantissa(clamp_e(uniform(-3, 1)));
          break;
        }
        const auto above = [&](const Q &x) {
          Q g = grid_round(x, f.precision, f.emin, true);
          if (g == x) g = grid_round(x + x * Q(Z(1), pow2(f.precision + 1)), f.precision, f.emin, true);
          return std::min(g, largest);
        };
        switch (next() % 4) {
          case 0: v = largest; break;
          case 1: v = above(c); break;
          case 2: v = above(c + c * Q(Z(1), Z(256))); break;
          default: v = std::min(largest, grid_round(c + (largest - c) * Q(Z(next() & 0xffffff) + 1, Z(1) << 24),
                                                     f.precision, f.emin, true));
        }
        break;
      }
      case Mode::Past: {
        // Clearly past the constant: the collision pattern anchored at |c| times
        // `factor` instead of at |c|: half of the elements exactly at the anchor (rounded away from zero to the
        // format), the others one to three spacings below it, every one on the far side of c by a margin. A
        // comparison with c that a widened node on the path (a synthesized node's unknown evaluation order, a
        // non-.approx PTX intrinsic's error bound; an .approx operation is exact)
        // leaves undecided at the exact collision is then decided, so the floating label can be. Not drawable
        // past the largest finite value.
        const Q c = mode.constant < 0 ? -mode.constant : mode.constant;
        const Q largest = largest_finite(f);
        if (c == 0 || mode.factor <= 1) return std::nullopt;
        const Q top = grid_round(c * mode.factor, f.precision, f.emin, true);
        if (top > largest) return std::nullopt;
        const long e = binade(top);
        Q below = grid_spacing(top, f.precision, f.emin);
        if (top == pow2_signed(e) && e > f.emin) below = below / 2;
        const uint64_t draw = next() % 6;
        v = top - Q(long(draw < 3 ? 0 : draw - 2)) * below;
        if (v <= c) v = top;
        return mode.constant < 0 ? -v : v;
      }
      case Mode::Collision: {
        const Q c = mode.constant < 0 ? -mode.constant : mode.constant;
        const Q largest = largest_finite(f);
        if (c == 0 || c > largest) return std::nullopt;
        const Q top = grid_round(c, f.precision, f.emin, false);
        if (top <= 0) return std::nullopt;
        const long e = binade(top);
        Q below = grid_spacing(top, f.precision, f.emin);
        if (top == pow2_signed(e) && e > f.emin) below = below / 2;
        // Half of the elements exactly at the constant (rounded toward zero to the format), the others one to
        // three spacings below it: a threshold or sentinel is met exactly, and differences stay distinct.
        const uint64_t draw = next() % 6;
        v = top - Q(long(draw < 3 ? 0 : draw - 2)) * below;
        if (v <= 0) v = top;
        return mode.constant < 0 ? -v : v;
      }
    }
    return negative ? -v : v;
  }
  const PreparedContext *context_;
  std::map<std::string, Input> inputs_;
  std::map<std::string, std::pair<std::string, Layout>> layouts_;  // "left\nraw" / "right\nraw"
  std::map<std::string, std::vector<std::string>> raws_;
  std::map<std::pair<std::string, std::vector<Z>>, Q> fixed_;
};

}  // namespace rg::cex
