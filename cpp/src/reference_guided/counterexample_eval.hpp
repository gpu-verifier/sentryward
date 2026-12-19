#pragma once
// The two evaluators of the counterexample probe (counterexample_probe.hpp).
//  - ArenaEval: the comparison's own Arena nodes of a family (both sides), ideal-real, exact where
//    cheap and by outward-rounded intervals elsewhere. It never creates or changes an Arena node.
//  - RawEval: the raw documents (the value IR as captured), in ideal mode (no rounding; used for the
//    floating range premise) or floating mode (each node rounded to its type, unknown summation
//    orders as error bounds, PTX .approx operations as the exact real operation; used for the hardware
//    label).
// Both memoize per output element in layers keyed by the binder nesting depth: a node is kept in the
// layer of its deepest free binder and that layer is cleared when the binder moves, so memory is
// bounded by the largest Fold body, not by the number of binder instances.
#include "constant_conversion.hpp"
#include "counterexample_inputs.hpp"
#include "input.hpp"
#include "sentryward/scalar_fold/graph.h"
#include "sentryward/equivalence/float_from_chars.h"
#include <chrono>
#include <regex>
#include <unordered_map>

namespace rg::cex {

struct Decline : std::exception {
  std::string reason;
  explicit Decline(std::string r) : reason(std::move(r)) {}
  const char *what() const noexcept override { return reason.c_str(); }
};

struct EvalLimits {
  uint64_t steps = 4000000;
  size_t memo_entries = 4000000;
  unsigned depth = 2500;
  std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
};

// The input elements one evaluation read (shared input, coordinates) -> stored bits.
using ReadLog = std::map<std::pair<std::string, std::vector<Z>>, Z>;

inline V decode_view(const Z &bits, unsigned storage_width, const std::string &type) {
  if (auto f = float_format(type)) {
    if (f->width != storage_width) return V::undef();
    if (auto v = decode_float(bits, *f)) return V::num(*v);
    // An all-ones exponent: an infinity with a zero fraction (not in E4M3), else NaN.
    const unsigned fraction = f->precision - 1;
    const bool e4m3 = f->width == 8 && f->precision == 4;
    if (!e4m3 && modz(bits, pow2(fraction)) == 0)
      return V::inf(bits >= pow2(f->width - 1) ? -1 : 1);
    return V::nan();
  }
  if (type == "pred") return V::num(bits != 0 ? 1 : 0);
  if (!integer_type(type)) return V::undef();
  const unsigned w = type_width(type);
  Z v = modz(bits, pow2(w));
  if (type[0] == 's' && v >= pow2(w - 1)) v -= pow2(w);
  return V::num(Q(v));
}

class ArenaEval {
public:
  ArenaEval(const Arena &a, InputModel &inputs, const Mode &mode, const EvalLimits &limits, ReadLog &reads)
      : arena_(a), inputs_(inputs), mode_(mode), limits_(limits), reads_(reads) { layers_.emplace_back(); }
  void bind(Id var, const Z &value) { env_[var] = {value, 0}; }
  // The floating range premise's obligations (Importer::range_premise_lower / upper of both sides): an evaluated
  // node listed there must lie at or above (below) its bound, else the input violates the premise.
  void premise(const std::unordered_map<Id, Q> *lower, const std::unordered_map<Id, Q> *upper) {
    premise_lower_.push_back(lower); premise_upper_.push_back(upper);
  }
  uint64_t premise_checks() const { return premise_checks_; }
  // The safeguard certificate's counterfactual: every constant term of a sum whose value
  // is in `terms` is multiplied by `factor` (a constant term: coefficient x the Arena's one, or coefficient x a
  // const node). Set before the first eval.
  void scale_terms(const std::set<Q> *terms, const Q &factor) { scaled_terms_ = terms; term_factor_ = factor; }
  V eval(Id n) { return ev(n, 0); }
  uint64_t steps() const { return steps_; }
  size_t peak_memo() const { return peak_; }
  std::map<std::string, uint64_t> fact_uncertain;

private:
  struct Binding { Z value; size_t depth; };
  const Arena &arena_;
  InputModel &inputs_;
  const Mode &mode_;
  EvalLimits limits_;
  ReadLog &reads_;
  std::unordered_map<Id, Binding> env_;
  std::vector<std::unordered_map<Id, V>> layers_;
  uint64_t steps_ = 0;
  size_t entries_ = 0, peak_ = 0;
  std::vector<const std::unordered_map<Id, Q> *> premise_lower_, premise_upper_;
  uint64_t premise_checks_ = 0;
  const std::set<Q> *scaled_terms_ = nullptr;
  Q term_factor_ = 1;

  void check_premise(Id id, const V &v) {
    for (int side = 0; side < 2; ++side)
      for (const auto *table : side ? premise_upper_ : premise_lower_) {
        if (!table) continue;
        auto it = table->find(id);
        if (it == table->end()) continue;
        ++premise_checks_;
        const V bound = V::num(it->second);
        const int c = order(v, bound);  // the value must be >= the lower (<= the upper) bound for certain
        if (side == 0 ? !(c == 1 || c == 0) : !(c == -1 || c == 0)) throw Decline("range_premise_not_satisfied");
      }
  }

  size_t layer_of(const Node &n) const {
    size_t d = 0;
    for (Id v : n.free) {
      auto it = env_.find(v);
      if (it == env_.end()) throw Decline("unbound_variable");
      d = std::max(d, it->second.depth);
    }
    return d;
  }
  void tick() {
    if (++steps_ > limits_.steps) throw Decline("step_budget");
    if ((steps_ & 0x3FF) == 0 && std::chrono::steady_clock::now() > limits_.deadline) throw Decline("time_budget");
  }
  void check_facts(const Node &n, const V &v) {
    if (!v.defined()) return;
    if (n.facts.finite && !v.is_num()) throw Decline("fact_violation_finite");
    if (n.bounds && v.is_num()) {
      if (v.hi < n.bounds->first || v.lo > n.bounds->second) throw Decline("fact_violation_bounds");
      if (v.lo < n.bounds->first || v.hi > n.bounds->second) ++fact_uncertain["bounds"];
    }
    if (n.bounds && v.infinite() && n.facts.finite) throw Decline("fact_violation_bounds");
    if (n.facts.pos && v.is_num() && v.hi <= 0) throw Decline("fact_violation_positive");
    if (n.facts.nn && v.is_num() && v.hi < 0) throw Decline("fact_violation_nonnegative");
  }
  // The value identity of an inexact result (V::o1, o2): the operation, its tag and data, and each operand's
  // exact value or identity (operands are memoized: evaluated by compute just before). None when an operand
  // has neither. O(operands).
  const V *known(Id x) const {
    const Node &m = arena_.nodes[x];
    if (m.op == "const" || m.op == "var") return nullptr;
    size_t d = 0;
    for (Id v : m.free) {
      auto it = env_.find(v);
      if (it == env_.end()) return nullptr;
      d = std::max(d, it->second.depth);
    }
    if (d >= layers_.size()) return nullptr;
    auto it = layers_[d].find(x);
    return it == layers_[d].end() ? nullptr : &it->second;
  }
  void identify(const Node &n, V &v) const {
    uint64_t h1 = hash_string(n.op) ^ mix64(hash_string(n.tag) + 1), h2 = mix64(h1 ^ 0x6a09e667f3bcc909ULL);
    const auto put = [&](uint64_t x, uint64_t y) { h1 = mix64(h1 ^ x); h2 = mix64(h2 + y * 0x9e3779b97f4a7c15ULL + 0x3c6ef372fe94f82bULL); };
    // Two independent hashes of an exact value: Boost's and one of its low limbs, sign and sizes.
    const auto low = [](const Z &z) { return (boost::multiprecision::abs(z) & Z(~uint64_t(0))).convert_to<uint64_t>(); };
    const auto second = [&](const Q &q) {
      return mix64(low(q.numerator()) * 0xff51afd7ed558ccdULL ^ mix64(low(q.denominator()) + zbits(q.numerator()) * 131 +
                   zbits(q.denominator()) * 7919 + (q < 0 ? 1 : 0)));
    };
    const auto value = [&](const Q &q, uint64_t tag) { put(uint64_t(hashq(q)) ^ tag, second(q) ^ tag); };
    for (const auto &q : n.data) value(q, 0);
    for (Id x : n.args) {
      const Node &m = arena_.nodes[x];
      if (m.op == "const") { value(m.data[0], 0x1111); continue; }
      if (m.op == "var") {
        auto it = env_.find(x);
        if (it == env_.end()) return;
        value(Q(it->second.value), 0x2222);
        continue;
      }
      const V *av = known(x);
      if (!av) return;
      if (av->exact()) value(av->lo, 0x3333);
      else if (av->o1) put(av->o1, av->o2);
      else if (av->infinite()) put(av->k == V::PInf ? 0x4444 : 0x5555, av->k == V::PInf ? 0x6666 : 0x7777);
      else return;
    }
    v.o1 = h1 | 1; v.o2 = h2;
  }
  Z exact_integer(Id x, unsigned depth) {
    const V v = ev(x, depth);
    auto z = integer(v);
    if (!z) throw Decline("inexact_integer_operand");
    return *z;
  }
  V ev(Id id, unsigned depth) {
    if (depth > limits_.depth) throw Decline("depth_limit");
    const Node &n = arena_.nodes[id];
    if (n.op == "const") return V::num(n.data[0]);
    if (n.op == "var") {
      auto it = env_.find(id);
      if (it == env_.end()) throw Decline("unbound_variable");
      return V::num(Q(it->second.value));
    }
    const size_t layer = layer_of(n);
    if (auto it = layers_[layer].find(id); it != layers_[layer].end()) return it->second;
    tick();
    V v = compute(id, n, depth + 1);
    if (v.is_num() && !v.exact() && !v.o1 && n.op != "select" && n.op != "fold") identify(n, v);
    check_facts(n, v);
    // The node's own facts tighten an enclosure that only partly respects them (outward rounding can leave an
    // enclosure of a nonnegative value slightly below zero, e.g. log(1 + exp(x)) under a square root). They hold
    // for every input the model admits; a certain violation already declined above.
    if (v.is_num() && !v.exact()) {
      Q lo = v.lo, hi = v.hi;
      if (n.bounds) { lo = std::max(lo, n.bounds->first); hi = std::min(hi, n.bounds->second); }
      if (n.facts.nn && lo < 0) lo = Q(0);
      if (lo != v.lo || hi != v.hi) { const auto o1 = v.o1, o2 = v.o2; v = lo == hi ? V::num(lo) : V::range(lo, hi); v.o1 = o1; v.o2 = o2; }
    }
    if (!premise_lower_.empty()) check_premise(id, v);
    layers_[layer].emplace(id, v);
    if (++entries_ > limits_.memo_entries) throw Decline("memo_budget");
    peak_ = std::max(peak_, entries_);
    return v;
  }
  V compute(Id id, const Node &n, unsigned depth) {
    const std::string &op = n.op;
    if (op == "infinity") return V::inf(n.data[0] > 0 ? 1 : -1);
    if (op == "undefined") return V::nan();
    if (op == "add") {
      V s = V::num(0);
      for (size_t i = 0; i < n.args.size(); ++i) {
        Q c = n.data[i];
        if (scaled_terms_) {
          const auto &m = arena_.nodes[n.args[i]];
          if (m.op == "const" && scaled_terms_->contains(c * m.data[0])) c *= term_factor_;
        }
        s = add(s, scale(c, ev(n.args[i], depth)));
      }
      return s;
    }
    if (op == "add_raw") {
      V s = V::num(0);
      for (Id x : n.args) s = add(s, ev(x, depth));
      return s;
    }
    if (op == "mul") {
      V p = V::num(n.data.empty() ? Q(1) : n.data[0]);
      for (Id x : n.args) p = mul(p, ev(x, depth));
      return p;
    }
    if (op == "recip") return recip(ev(n.args[0], depth));
    if (op == "exp" || op == "exp2") return exp_v(ev(n.args[0], depth), op == "exp2");
    if (op == "log" || op == "log2") return log_v(ev(n.args[0], depth), op == "log2");
    if (op == "sqrt") return sqrt_v(ev(n.args[0], depth), false);
    if (op == "reciprocalsqrt") return sqrt_v(ev(n.args[0], depth), true);
    if (op == "tanh") return tanh_v(ev(n.args[0], depth));
    if (op == "erf") return erf_v(ev(n.args[0], depth));
    if (op == "asin") return asin_v(ev(n.args[0], depth));
    if (op == "sin" || op == "cos") return trig_v(ev(n.args[0], depth), op == "cos");
    if (op == "power") return power_v(ev(n.args[0], depth), ev(n.args[1], depth));
    if (op == "abs") {
      const V x = ev(n.args[0], depth);
      if (x.infinite()) return V::inf(1);
      if (!x.is_num()) return x;
      if (x.lo >= 0) return x;
      if (x.hi <= 0) return scale(Q(-1), x);
      return V::range(Q(0), std::max(-x.lo, x.hi));
    }
    if (op == "floor") return floor_v(ev(n.args[0], depth));
    if (op == "ceil") return scale(Q(-1), floor_v(scale(Q(-1), ev(n.args[0], depth))));
    if (op == "round_even") {
      const V x = ev(n.args[0], depth);
      if (!x.is_num()) return V::undef();
      if (x.exact()) {
        const Z f = floor_q(x.lo);
        const Q r = x.lo - Q(f);
        Z k = r < Q(1, 2) ? f : r > Q(1, 2) ? f + 1 : (f % 2 == 0 ? f : f + 1);
        return V::num(Q(k));
      }
      return V::range(Q(floor_q(x.lo)), Q(ceil_q(x.hi)));
    }
    if (op == "compare") {
      if (!n.data.empty() || n.args.size() != 2) throw Decline("op:compare_with_data");
      return compare(n.tag, ev(n.args[0], depth), ev(n.args[1], depth));
    }
    if (op == "select") {
      const int t = truth(ev(n.args[0], depth));
      if (t < 0) return V::undef();
      if (t == 1) return ev(n.args[1], depth);
      if (t == 0) return ev(n.args[2], depth);
      return hull(ev(n.args[1], depth), ev(n.args[2], depth));
    }
    if (op == "max" || op == "masked_max") {
      V m = V::inf(-1);
      for (Id x : n.args) m = maximum(m, ev(x, depth));
      return m;
    }
    if (op == "clamp") {
      const V x = ev(n.args[0], depth);
      const V lo = V::num(n.data[0]), hi = V::num(n.data[1]);
      return maximum(lo, scale(Q(-1), maximum(scale(Q(-1), hi), scale(Q(-1), x))));
    }
    if (op == "first_argmax") {
      std::vector<V> values;
      for (Id x : n.args) values.push_back(ev(x, depth));
      for (const auto &v : values) if (!v.defined() || v.is_nan()) return V::undef();
      // Candidates: members that may equal the maximum.
      V top = V::inf(-1);
      for (const auto &v : values) top = maximum(top, v);
      std::vector<size_t> candidates;
      for (size_t i = 0; i < values.size(); ++i) {
        const int c = order(values[i], top);
        if (c != -1) candidates.push_back(i);
      }
      if (candidates.empty()) return V::undef();
      // The first candidate is the argmax when it surely equals every later candidate or exceeds it.
      bool first_certain = true;
      for (size_t i = 0; i < values.size(); ++i) {
        if (i == candidates.front()) continue;
        const int c = order(values[candidates.front()], values[i]);
        if (i < candidates.front() ? c != 1 : (c != 1 && c != 0)) { first_certain = false; break; }
      }
      if (first_certain) return V::num(n.data[candidates.front()]);
      Q lo = n.data[candidates.front()], hi = lo;
      for (size_t i : candidates) { lo = std::min(lo, n.data[i]); hi = std::max(hi, n.data[i]); }
      return V::range(lo, hi);
    }
    if (op == "fold") {
      const Id var = n.data[0].numerator().convert_to<Id>();
      const Z count = n.data[1].numerator();
      V acc = ev(n.args[0], depth);
      if (n.tag != "Sum" && n.tag != "Max") throw Decline("op:fold_" + n.tag);
      const size_t d = layers_.size();
      layers_.emplace_back();
      auto saved = env_.find(var) != env_.end() ? std::optional<Binding>(env_[var]) : std::nullopt;
      for (Z k = 0; k < count; ++k) {
        tick();
        env_[var] = {k, d};
        entries_ -= layers_[d].size();
        layers_[d].clear();
        const V e = ev(n.args[1], depth);
        acc = n.tag == "Sum" ? add(acc, e) : maximum(acc, e);
        if (!acc.defined() || acc.is_nan()) break;
      }
      entries_ -= layers_[d].size();
      layers_.pop_back();
      if (saved) env_[var] = *saved; else env_.erase(var);
      return acc;
    }
    if (op == "idiv" || op == "imod") {
      const V x = ev(n.args[0], depth);
      const Z d = n.data[0].numerator();
      if (!x.is_num() || d <= 0) return V::undef();
      if (auto z = integer(x)) {
        const Z q = floorz(*z, d);
        return V::num(Q(op == "idiv" ? q : *z - q * d));
      }
      if (op == "idiv") return V::range(Q(floor_q(x.lo / Q(d))), Q(floor_q(x.hi / Q(d))));
      return V::range(Q(0), Q(d - 1));
    }
    if (op == "floor_quotient" && n.args.size() == 2) {
      const V x = ev(n.args[0], depth), y = ev(n.args[1], depth);
      const auto zx = integer(x), zy = integer(y);
      if (!zx || !zy) throw Decline("op:floor_quotient_inexact");
      if (*zy <= 0) return V::undef();
      return V::num(Q(floorz(*zx, *zy)));
    }
    if (op == "word") {
      const unsigned w = n.data[0].numerator().convert_to<unsigned>();
      const V x = ev(n.args[0], depth);
      if (auto z = integer(x)) return V::num(Q(modz(*z, pow2(w))));
      if (!x.is_num()) return V::undef();
      return V::range(Q(0), Q(pow2(w) - 1));
    }
    if (op == "signed") {
      const unsigned w = n.data[0].numerator().convert_to<unsigned>();
      const V x = ev(n.args[0], depth);
      if (auto z = integer(x)) {
        Z v = modz(*z, pow2(w));
        if (v >= pow2(w - 1)) v -= pow2(w);
        return V::num(Q(v));
      }
      if (!x.is_num()) return V::undef();
      return V::range(-Q(pow2(w - 1)), Q(pow2(w - 1) - 1));
    }
    if (op == "word_or" || op == "xor") {
      const Z x = exact_integer(n.args[0], depth), y = exact_integer(n.args[1], depth);
      if (op == "word_or") {
        const unsigned w = n.data[0].numerator().convert_to<unsigned>();
        return V::num(Q(Z(modz(x, pow2(w)) | modz(y, pow2(w)))));
      }
      if (x < 0 || y < 0) throw Decline("op:xor_negative");
      return V::num(Q(Z(x ^ y)));
    }
    if (op == "word_shr") {
      const Z x = exact_integer(n.args[0], depth), s = exact_integer(n.args[1], depth);
      const unsigned w = n.data[0].numerator().convert_to<unsigned>();
      const bool sign = n.data[1] != 0;
      if (s < 0) return V::undef();
      const unsigned amount = s >= Z(w) ? w : s.convert_to<unsigned>();
      if (amount >= w) return V::num(Q(sign ? floorz(x, pow2(w)) : Z(0)));
      return V::num(Q(floorz(x, pow2(amount))));
    }
    if (op == "word_shl") {
      const Z x = exact_integer(n.args[0], depth), s = exact_integer(n.args[1], depth);
      const unsigned w = n.data[0].numerator().convert_to<unsigned>();
      if (s < 0) return V::undef();
      if (s >= Z(w)) return V::num(0);
      return V::num(Q(modz(Z(x * pow2(s.convert_to<unsigned>())), pow2(w))));
    }
    if (op == "extractbits") {
      const Z x = exact_integer(n.args[0], depth);
      const unsigned lo = n.data[0].numerator().convert_to<unsigned>(), count = n.data[1].numerator().convert_to<unsigned>();
      return V::num(Q(modz(floorz(x, pow2(lo)), pow2(count))));
    }
    if (op == "constant_bit_mask") {
      const Z x = exact_integer(n.args[0], depth);
      const Z mask = n.data[0].numerator();
      const unsigned w = n.data[1].numerator().convert_to<unsigned>();
      return V::num(Q(Z(modz(x, pow2(w)) & mask)));
    }
    if (op == "read") return read(n, depth);
    if (op == "readbits") return readbits(n, depth);
    if (op == "floatbits") {
      const V x = ev(n.args[0], depth);
      const auto f = float_format(n.tag);
      if (!f || !x.exact() || x.lo == 0) throw Decline("op:floatbits_inexact");
      if (auto bits = encode_float(x.lo, *f)) return V::num(Q(*bits));
      throw Decline("op:floatbits_not_representable");
    }
    if (op == "ideal_lse") {
      // ln(mass) + ln(2) * pivot (importer compiler_lse).
      const V mass = ev(n.args[0], depth), pivot = ev(n.args[1], depth);
      return add(log_v(mass, false), mul(log_v(V::num(2), false), pivot));
    }
    throw Decline("op:" + op);
  }
  V read(const Node &n, unsigned depth) {
    const auto split = n.tag.find('\n');
    if (split == std::string::npos) throw Decline("op:read_tag");
    const std::string input = n.tag.substr(0, split), interpretation = n.tag.substr(split + 1);
    std::string type = interpretation.starts_with("real:") ? interpretation.substr(5) : interpretation;
    const bool byte_address = type.starts_with("byte-address:");
    if (byte_address) type = type.substr(13);
    auto *in = inputs_.input(input);
    if (!in) throw Decline("read_unknown_input");
    std::vector<Z> coords;
    if (byte_address) {
      // An unresolved typed read (Importer::typed_read): the element at a canonical byte offset; it must be one
      // whole element of the input (else the read crosses elements or leaves the input: decline).
      if (n.args.size() != 1) throw Decline("op:read_byte_address_arity");
      const auto layout = inputs_.canonical_layout(input);
      if (!layout || type_width(type) != in->element_bytes.convert_to<unsigned>() * 8) throw Decline("op:read_byte_address_layout");
      const auto at = InputModel::locate(*layout, exact_integer(n.args[0], depth));
      if (!at || at->second != 0) throw Decline("read_byte_address_outside_input");
      coords = at->first;
    } else
      for (Id x : n.args) {
        const Z c = exact_integer(x, depth);
        if (c < 0) throw Decline("read_coordinate_outside_shape");
        coords.push_back(c);
      }
    if (coords.size() != in->shape.size()) throw Decline("read_rank");
    for (size_t j = 0; j < coords.size(); ++j)
      if (coords[j] >= in->shape[j]) throw Decline("read_coordinate_outside_shape");
    const auto bits = inputs_.bits(mode_, input, coords, type);
    if (!bits) throw Decline("input_not_drawable:" + input);
    reads_[{input, coords}] = *bits;
    const unsigned width = in->element_bytes.convert_to<unsigned>() * 8;
    const V v = decode_view(*bits, width, type);
    if (!v.defined()) throw Decline("read_interpretation:" + type);
    return v;
  }
  V readbits(const Node &n, unsigned depth) {
    const Z address = exact_integer(n.args[0], depth);
    const unsigned count = n.data[0].numerator().convert_to<unsigned>();
    std::string raw = n.tag;
    if (raw.starts_with("canonical:")) throw Decline("op:readbits_canonical");
    const auto located = inputs_.raw_layout(raw);
    if (!located) throw Decline("readbits_unmapped:" + raw);
    const auto &[shared, layout] = *located;
    auto *in = inputs_.input(shared);
    if (!in) throw Decline("readbits_unmapped:" + raw);
    Z word = 0;
    const unsigned bytes = (count + 7) / 8;
    for (unsigned k = 0; k < bytes; ++k) {
      const auto at = InputModel::locate(layout, address + k);
      if (!at) throw Decline("readbits_outside_input");
      const std::string storage = in->storage.empty() ? "u" + std::to_string(in->element_bytes.convert_to<unsigned>() * 8) : in->storage;
      const auto bits = inputs_.bits(mode_, shared, at->first, storage);
      if (!bits) throw Decline("input_not_drawable:" + shared);
      reads_[{shared, at->first}] = *bits;
      const Z byte = modz(floorz(*bits, pow2(8 * at->second)), Z(256));
      word += byte * pow2(8 * k);
    }
    return V::num(Q(modz(word, pow2(count))));
  }
};

// ---------------------------------------------------------------------------------------------
// Raw document evaluation.
struct RawSide {
  const std::vector<RawNode> *nodes = nullptr;
  const J *meta = nullptr;
  const J *inputs = nullptr;  // mapping "<side>_inputs"
  const std::vector<std::vector<Id>> *free = nullptr;  // free levels per raw node (Importer::free)
  bool kernel = false;
  std::string side;  // "left" (reference) or "right" (kernel): the mapping side of its raw allocation names
};

class RawEval {
public:
  enum class Mode { Ideal, Floating };
  RawEval(const RawSide &side, InputModel &inputs, const cex::Mode &input_mode, Mode mode,
          const EvalLimits &limits)
      : s_(side), inputs_(inputs), input_mode_(input_mode), mode_(mode), limits_(limits) {
    layers_.emplace_back();
  }
  // The value of a family element: the piece coordinates bind levels 0..k-1 for the coordinate
  // bindings, whose values bind the body's levels.
  V family(const J &family, const std::vector<Z> &coords) {
    std::map<Id, Z> piece;
    for (size_t i = 0; i < coords.size(); ++i) piece[Id(i)] = coords[i];
    if (family.contains("coordinate_bindings")) {
      std::vector<Z> original;
      for (const auto &binding : family.at("coordinate_bindings")) {
        set_env(piece);
        const V v = edge(Edge(binding), 0);
        auto z = integer(v);
        if (!z) throw Decline("raw_binding_inexact");
        original.push_back(*z);
      }
      piece.clear();
      for (size_t i = 0; i < original.size(); ++i) piece[Id(i)] = original[i];
    }
    set_env(piece);
    // An output stored as the bits of a floating value (a trailing Bitcast float -> integer of the same width, e.g.
    // st.b32 of an f32) holds that value: its bits are not evaluated (the comparison reads the output the same way).
    Edge body(family.at("body"));
    static const std::regex trailing(R"(^(.*?)\s*;?\s*Bitcast\s*\(\s*(e4m3|e5m2|f16|bf16|f32|f64)\s*->\s*[bus](8|16|32|64)\s*\)\s*$)");
    for (std::smatch m; std::regex_match(body.conversion, m, trailing);) {
      body.conversion = m[1].str();
      body.converted_type = m[2].str();
    }
    output_type = type_of(body);
    V r = edge(body, 0);
    // A packed output word of one field (e.g. a bf16 output stored through integer moves): its value.
    if (r.packed && r.packed->fields.size() == 1 && r.packed->fields[0].offset == 0 && modz(r.packed->bits, pow2(r.packed->width)) == 0) {
      output_type = r.packed->fields[0].format;
      return r.packed->fields[0].value;
    }
    if (r.packed) throw Decline("raw_packed_output");
    return r;
  }
  // The value of a scalar root (no free index level; a decided branch condition): memoized across calls of one
  // evaluator, so roots sharing nodes (one input element read by several conditions) evaluate them once.
  V scalar(const Edge &root) { return edge(root, 0); }
  bool range_ok = true;      // ideal mode: every floating node inside its type's finite range
  std::string first_range_violation;
  std::string first_unknown;  // the first node whose value this evaluator could not enclose
  std::string output_type;    // the type of the last family() body (its stored format)
  // After a Decline: the raw nodes being evaluated when it was thrown (outermost first, the last 8) and the
  // conversion being applied, if any. Diagnostics only. O(depth).
  J decline_path() const {
    J path = J::array();
    const size_t from = stack_.size() > 8 ? stack_.size() - 8 : 0;
    for (size_t k = from; k < stack_.size(); ++k) {
      const RawNode &n = node(stack_[k]);
      std::string d = n.kind + ":" + n.name + ":" + n.type;
      if (!n.attributes.empty()) d += ":" + n.attributes.substr(0, 160);
      path.push_back(d);
    }
    J r{{"nodes", path}};
    if (!stack_.empty()) {
      J operands = J::array();
      for (const auto &e : node(stack_.back()).operands) {
        const RawNode &o = node(e.node);
        operands.push_back(o.kind + ":" + o.name + ":" + o.type + (e.conversion.empty() ? "" : " [" + e.conversion.substr(0, 120) + "]"));
      }
      r["innermost_operands"] = operands;
    }
    if (!converting_.empty()) r["conversion"] = converting_.substr(0, 200);
    return r;
  }

private:
  struct Binding { Z value; size_t depth; };
  const RawSide s_;  // by value: callers pass a temporary
  InputModel &inputs_;
  const cex::Mode &input_mode_;
  Mode mode_;
  EvalLimits limits_;
  std::unordered_map<Id, Binding> env_;
  std::vector<std::unordered_map<Id, V>> layers_;
  uint64_t steps_ = 0;
  size_t entries_ = 0;
  std::vector<Id> stack_;   // nodes under evaluation (decline_path)
  std::string unknown_reason_;  // why the node being computed became unknown, when known (first_unknown)
  std::string converting_;  // the conversion under evaluation (decline_path)

  void set_env(const std::map<Id, Z> &values) {
    env_.clear();
    layers_.assign(1, {});
    entries_ = 0;
    for (const auto &[level, v] : values) env_[level] = {v, 0};
  }
  void tick() {
    if (++steps_ > limits_.steps) throw Decline("raw_step_budget");
    if ((steps_ & 0x3FF) == 0 && std::chrono::steady_clock::now() > limits_.deadline) throw Decline("time_budget");
  }
  const RawNode &node(Id i) const {
    if (i >= s_.nodes->size()) throw Decline("raw_node_outside");
    return (*s_.nodes)[i];
  }
  std::string type_of(const Edge &e) const {
    return e.converted_type.empty() ? node(e.node).type : e.converted_type;
  }
  V edge(const Edge &e, unsigned depth) {
    V v = value(e.node, depth);
    if (!e.conversion.empty()) {
      converting_ = e.conversion;
      stack_.push_back(e.node);
      v = convert(v, e.conversion, node(e.node).type);
      stack_.pop_back();
      converting_.clear();
    }
    return v;
  }
  V value(Id i, unsigned depth) {
    if (depth > limits_.depth) throw Decline("raw_depth_limit");
    const RawNode &n = node(i);
    if (n.kind == "Index") {
      auto it = env_.find(n.level);
      if (it == env_.end()) throw Decline("raw_unbound_level");
      return V::num(Q(it->second.value));
    }
    size_t layer = 0;
    for (Id level : (*s_.free)[i]) {
      auto it = env_.find(level);
      if (it == env_.end()) throw Decline("raw_unbound_level");
      layer = std::max(layer, it->second.depth);
    }
    if (auto it = layers_[layer].find(i); it != layers_[layer].end()) return it->second;
    tick();
    stack_.push_back(i);
    V v = compute(n, depth + 1);
    stack_.pop_back();
    // Value identity (V::o1, o2): one raw node at one binding of its free levels is one value.
    if (v.is_num() && !v.exact() && !v.o1) {
      uint64_t h1 = mix64(uint64_t(i) * 0x9e3779b97f4a7c15ULL + 0x51), h2 = mix64(uint64_t(i) ^ 0xc2b2ae3d27d4eb4fULL);
      for (Id level : (*s_.free)[i]) {
        const Z &z = env_.at(level).value;
        const uint64_t lo = (boost::multiprecision::abs(z) & Z(~uint64_t(0))).convert_to<uint64_t>();
        h1 = mix64(h1 ^ (lo + level)); h2 = mix64(h2 + lo * 0xff51afd7ed558ccdULL + level + (z < 0));
      }
      v.o1 = h1 | 1; v.o2 = h2;
    }
    if (!v.defined() && !v.packed && first_unknown.empty()) {
      first_unknown = n.kind + ":" + n.name + ":" + n.type + (n.attributes.empty() ? "" : ":" + n.attributes);
      // Its operands' values as this evaluator held them (diagnostics only): an
      // enclosure that meets zero under a reciprocal, an operand already unknown, or a possible overflow.
      std::string operands;
      for (const auto &e : n.operands) {
        const V *found = nullptr;
        for (auto layer = layers_.rbegin(); layer != layers_.rend() && !found; ++layer)
          if (auto it = layer->find(e.node); it != layer->end()) found = &it->second;
        std::string d = "?";
        if (found) {
          if (found->packed) d = "packed";
          else if (found->is_num()) {
            bool ok1 = true, ok2 = true;
            const long double lo = to_ld(found->lo, false, ok1), hi = to_ld(found->hi, true, ok2);
            char buffer[96];
            std::snprintf(buffer, sizeof buffer, found->exact() ? "%.6Lg" : "[%.6Lg, %.6Lg]", lo, hi);
            d = buffer;
          } else d = found->json().dump();
        }
        operands += (operands.empty() ? "" : ", ") + d;
      }
      if (!unknown_reason_.empty()) first_unknown += " (" + unknown_reason_ + ")";
      first_unknown += " operands: " + operands;
    }
    unknown_reason_.clear();
    if (const auto f = float_format(n.type); f && v.is_num() && mode_ == Mode::Ideal && n.kind != "Constant") {
      const Q largest = largest_finite(*f);
      if (v.hi > largest || v.lo < -largest) {
        range_ok = false;
        if (first_range_violation.empty())
          first_range_violation = n.kind + ":" + n.name + ":" + n.type;
      }
    }
    layers_[layer].emplace(i, v);
    if (++entries_ > limits_.memo_entries) throw Decline("raw_memo_budget");
    return v;
  }
  // ----- floating rounding
  // Whether raw node n of the kernel side is a PTX .approx operation (read as the exact real operation): a PTX
  // intrinsic spelled .approx (PtxSin, PtxCos, PtxLog2, PtxSqrt, PtxReciprocalSqrt, PtxTanh, PtxReciprocal,
  // PtxExp2 with source=...approx...) or the image of ex2.approx, rcp.approx or div.approx
  // (instruction_mode::approximate).
  bool approximate(const RawNode &n) const {
    if (!s_.kernel) return false;
    if (n.name.starts_with("Ptx") && n.attributes.find(".approx") != std::string::npos) return true;
    // Intrinsics the PTX ISA defines only as approximations, whatever their spelling.
    static const std::set<std::string> approximate_only{"PtxSin", "PtxCos", "PtxLog2", "PtxExp2", "PtxTanh",
                                                        "PtxReciprocalSqrt"};
    if (approximate_only.contains(n.name)) return true;
    return sentryward::scalar_fold::instruction_mode::approximate(n.name, n.instruction);
  }
  // `rounding`: the IEEE direction a conversion states explicitly (explicit_rounding), or 0 (any direction).
  V round_to(const std::string &type, const V &v, const RawNode *n, char rounding = 0) {
    if (mode_ == Mode::Ideal || !v.is_num()) return v;
    const auto f = float_format(type);
    if (!f) return v;
    if (n && approximate(*n)) {
      // An .approx operation is the exact real operation: its enclosure of the real result, not
      // rounded to the format, not widened by the PTX error bound, and never an overflow. .ftz keeps
      // its meaning: a subnormal result is a zero (the enclosure takes zero when it meets the
      // subnormal range; a subnormal operand flushed to zero is not modelled, as for every node).
      Q lo = v.lo, hi = v.hi;
      const Q normal = Q(Z(1), pow2(unsigned(-f->emin)));
      const bool flush = n->attributes.find("flush_to_zero") != std::string::npos ||
                         n->attributes.find(".ftz") != std::string::npos ||
                         (n->instruction & sentryward::scalar_fold::instruction_mode::flush);
      if (flush && lo < normal && hi > -normal) {
        if (lo > 0) lo = 0;
        if (hi < 0) hi = 0;
      }
      return V::range(lo, hi);
    }
    Q lo = grid_round(v.lo, f->precision, f->emin, false), hi = grid_round(v.hi, f->precision, f->emin, true);
    const Q largest = largest_finite(*f);
    if (hi > largest || lo < -largest) {  // a possible overflow: unknown here
      if (unknown_reason_.empty()) unknown_reason_ = "possible overflow of " + type;
      return V::undef();
    }
    // One rounding in a stated direction: an instruction or conversion with an
    // explicit rounding modifier rounds its exact result once in that direction (PTX ISA: add, mul and fma with a
    // rounding modifier are never contracted or reassociated by the optimizer; cvt rounds once). The direction is
    // monotone, so the two ends of the exact result's enclosure rounded in it enclose the hardware value; an exact
    // operand chain stays exact (e.g. the fma.rm / fma.rn steps of CUDA's expf, whose integer part then feeds a
    // shift). Not used where a widening applies (synthesized forms, .ftz near the subnormal range): those keep
    // the outward rounding below.
    const auto stated = [&](char r) {
      return V::range(grid_round_mode(v.lo, f->precision, f->emin, r), grid_round_mode(v.hi, f->precision, f->emin, r));
    };
    if (!n) return rounding ? stated(rounding) : V::range(lo, hi);
    {
      const auto &attr = n->attributes;
      const Q m = std::max(lo < 0 ? -lo : lo, hi < 0 ? -hi : hi);
      Q rel = 0, absolute = 0;
      // Operations whose result is exact in the format (absolute value, negation, maximum, minimum, selection,
      // integral roundings of a value of the format): no rounding, no order, nothing to widen.
      static const std::set<std::string> exact_ops{"Absolute", "Negate", "Maximum", "Minimum", "Select", "Floor",
                                                   "Ceil", "Trunc", "Round", "PtxRoundIntegral"};
      if (exact_ops.contains(n->name)) return V::range(lo, hi);
      // .ftz: a subnormal result becomes a zero (the interval takes zero and the smallest normal when it meets
      // the subnormal range). A subnormal operand flushed to zero is not modelled (a limit of the label).
      const Q normal = Q(Z(1), pow2(unsigned(-f->emin)));
      if ((attr.find("flush_to_zero") != std::string::npos || attr.find(".ftz") != std::string::npos ||
           (n->instruction & sentryward::scalar_fold::instruction_mode::flush)) && lo < normal && hi > -normal)
        absolute += normal;
      // An operation that is no single instruction image (a synthesized, reassociated or ideal form of the
      // kernel side): its hardware evaluation order is unknown; widen by 2^(6 - precision) of its magnitude.
      namespace mode = sentryward::scalar_fold::instruction_mode;
      const bool synthesized = s_.kernel && (n->instruction == 0 || (n->instruction & mode::synthesized) ||
                                             attr.find("ideal_arithmetic") != std::string::npos);
      if (synthesized) rel += Q(Z(1), pow2(f->precision - 6));
      // PTX intrinsics that are not .approx (an .approx one returned above, exact): relative 2^-20
      // (2^-(p-2) for narrow types), lg2/sin/cos also absolute 2^-20, tanh relative 2^-9.
      const auto &name = n->name;
      if (s_.kernel && (attr.find("approx") != std::string::npos || name.starts_with("Ptx"))) {
        rel += Q(Z(1), pow2(std::min(20u, f->precision - 2)));
        if (name.find("Log") != std::string::npos || name.find("Sin") != std::string::npos ||
            name.find("Cos") != std::string::npos)
          absolute += Q(Z(1), pow2(20));
      }
      if (name == "PtxTanh" || (s_.kernel && name == "Tanh")) rel += Q(Z(1), pow2(9));
      // The reference's library functions (CUDA libm under PyTorch): a few ulps, not correctly rounded.
      static const std::set<std::string> library{"Exp", "Exp2", "Log", "Log2", "Sqrt", "Rsqrt", "Tanh", "Erf",
                                                 "Sin", "Cos", "Power", "Asin"};
      if (!s_.kernel && library.contains(name)) rel += Q(Z(4), pow2(f->precision - 1));
      if (rel == 0 && absolute == 0)
        if (const char r = s_.kernel ? explicit_rounding(attr) : 0) return stated(r);
      lo -= rel * m + absolute;
      hi += rel * m + absolute;
    }
    return V::range(lo, hi);
  }
  // ----- packed words (floating mode): integer words holding encodings of floating enclosures. A word built
  // from a value's bits (a Bitcast float -> integer of an inexact value, e.g. a bf16x2 pack) keeps the value as a
  // field; shifts, masks, disjoint ors, byte permutes and narrowings move whole fields; a Bitcast back to the
  // field's format returns the value. Anything that would cut a field or read its bits declines. O(fields).
  static std::optional<Packed> as_packed(const V &v, unsigned width) {
    if (v.packed) { Packed p = *v.packed; return p; }
    auto z = integer(v);
    if (!z) return std::nullopt;
    Packed p; p.width = width; p.bits = modz(*z, pow2(width));
    return p;
  }
  V finish(Packed p, const std::string &t) {
    p.bits = modz(p.bits, pow2(p.width));
    if (p.fields.empty()) return V::num(Q(wrap(p.bits, t)));
    V v; v.packed = std::make_shared<const Packed>(std::move(p));
    return v;
  }
  // Keep bits [0, w) of p (fields wholly inside kept, wholly outside dropped, cut -> decline).
  static Packed truncate(Packed p, unsigned w) {
    for (const auto &f : p.fields)
      if (f.bias_hi != 0 && w < f.offset + f.width) throw Decline("raw_packed_bias");
    p.bits = modz(p.bits, pow2(w));
    std::vector<PackedField> kept;
    for (auto &f : p.fields) {
      if (f.offset + f.width <= w) kept.push_back(std::move(f));
      else if (f.offset < w) throw Decline("raw_packed_cut");
    }
    p.fields = std::move(kept);
    p.width = w;
    return p;
  }
  static Packed shift_left(Packed p, unsigned s) {
    for (const auto &f : p.fields)
      if (f.bias_hi != 0) throw Decline("raw_packed_bias");
    p.bits = p.bits * pow2(s);
    for (auto &f : p.fields) f.offset += s;
    const unsigned width = p.width;
    return truncate(std::move(p), width);
  }
  static Packed shift_right(Packed p, unsigned s) {
    // The high half of an f32 encoding (with any bias below 2^16): its bf16 truncation, or with the bias one of the
    // two bf16 neighbours. Enclosed by rounding the value to bf16 in either direction.
    if (s == 16 && p.fields.size() == 1 && p.fields[0].offset == 0 && p.fields[0].width == 32 &&
        p.fields[0].format == "f32" && modz(p.bits, pow2(32)) == 0) {
      const auto &f = p.fields[0];
      PackedField g; g.offset = 0; g.width = 16; g.format = "bf16";
      if (f.value.is_num()) {
        const auto b = *float_format("bf16");
        const Q lo = grid_round(f.value.lo, b.precision, b.emin, false), hi = grid_round(f.value.hi, b.precision, b.emin, true);
        const Q largest = largest_finite(b);
        g.value = hi > largest || lo < -largest ? V::undef() : V::range(lo, hi);
      } else g.value = f.value.infinite() ? f.value : V::undef();
      Packed r; r.width = p.width; r.fields.push_back(std::move(g));
      return r;
    }
    for (const auto &f : p.fields)
      if (f.bias_hi != 0) throw Decline("raw_packed_bias");
    p.bits = floorz(p.bits, pow2(s));
    std::vector<PackedField> kept;
    for (auto &f : p.fields) {
      if (f.offset >= s) { f.offset -= s; kept.push_back(std::move(f)); }
      else if (f.offset + f.width > s) throw Decline("raw_packed_cut");
    }
    p.fields = std::move(kept);
    return p;
  }
  // An exact mask: a field under all ones is kept, under all zeros dropped, otherwise declined.
  static Packed mask(Packed p, const Z &m) {
    for (const auto &f : p.fields)
      if (f.bias_hi != 0) throw Decline("raw_packed_bias");
    p.bits = modz(p.bits, pow2(p.width)) & m;
    std::vector<PackedField> kept;
    for (auto &f : p.fields) {
      const Z part = modz(floorz(m, pow2(f.offset)), pow2(f.width));
      if (part == pow2(f.width) - 1) kept.push_back(std::move(f));
      else if (part != 0) throw Decline("raw_packed_mask");
    }
    p.fields = std::move(kept);
    return p;
  }
  // a | b (also a + b and a ^ b) when no bit can be one in both: the fields of each lie under zero known bits
  // and no field of the other.
  static Packed disjoint_or(const Packed &a, const Packed &b) {
    for (const auto *x : {&a, &b})
      for (const auto &f : x->fields)
        if (f.bias_hi != 0) throw Decline("raw_packed_bias");
    const auto clear = [](const Packed &x, const PackedField &f) {
      if (modz(floorz(x.bits, pow2(f.offset)), pow2(f.width)) != 0) return false;
      for (const auto &g : x.fields)
        if (g.offset < f.offset + f.width && f.offset < g.offset + g.width) return false;
      return true;
    };
    if ((modz(a.bits, pow2(a.width)) & modz(b.bits, pow2(b.width))) != 0) throw Decline("raw_packed_overlap");
    for (const auto &f : a.fields) if (!clear(b, f)) throw Decline("raw_packed_overlap");
    for (const auto &f : b.fields) if (!clear(a, f)) throw Decline("raw_packed_overlap");
    Packed r;
    r.width = std::max(a.width, b.width);
    r.bits = a.bits | b.bits;
    r.fields = a.fields;
    r.fields.insert(r.fields.end(), b.fields.begin(), b.fields.end());
    return r;
  }
  // prmt: every byte-aligned field must map to consecutive result bytes in order.
  static Packed byte_permute(const Packed &x, const Packed &y, unsigned control) {
    Packed both = disjoint_or(x, shift_left_wide(y, 32));
    Packed r; r.width = 32;
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned sel = (control >> (4 * i)) & 15, lane = sel & 7;
      for (const auto &f : both.fields)
        if (f.offset < 8 * lane + 8 && 8 * lane < f.offset + f.width && (sel & 8)) throw Decline("raw_packed_sign_replicate");
      if (sel & 8) {
        const Z byte = modz(floorz(both.bits, pow2(8 * lane)), Z(256));
        r.bits += (byte >= 128 ? Z(255) : Z(0)) * pow2(8 * i);
      } else r.bits += modz(floorz(both.bits, pow2(8 * lane)), Z(256)) * pow2(8 * i);
    }
    for (const auto &f : both.fields) {
      if (f.offset % 8 || f.width % 8) throw Decline("raw_packed_unaligned");
      const unsigned first = f.offset / 8, n = f.width / 8;
      std::optional<unsigned> at;
      for (unsigned i = 0; i < 4; ++i) {
        const unsigned sel = (control >> (4 * i)) & 15;
        if (!(sel & 8) && (sel & 7) == first) { at = i; break; }
      }
      if (!at) {
        for (unsigned i = 0; i < 4; ++i) {
          const unsigned lane = (control >> (4 * i)) & 7;
          if (lane >= first && lane < first + n) throw Decline("raw_packed_cut");
        }
        continue;  // not selected
      }
      if (*at + n > 4) throw Decline("raw_packed_cut");
      for (unsigned k = 0; k < n; ++k)
        if ((((control >> (4 * (*at + k))) & 15)) != first + k) throw Decline("raw_packed_cut");
      for (unsigned i = 0; i < 4; ++i) {
        const unsigned sel = (control >> (4 * i)) & 15;
        if (i >= *at && i < *at + n) continue;
        if ((sel & 7) >= first && (sel & 7) < first + n) throw Decline("raw_packed_cut");
      }
      PackedField g = f; g.offset = 8 * *at;
      r.fields.push_back(std::move(g));
    }
    return r;
  }
  static Packed shift_left_wide(Packed p, unsigned s) {
    p.bits = p.bits * pow2(s);
    for (auto &f : p.fields) f.offset += s;
    p.width += s;
    return p;
  }
  // The floating value of a packed word read back as `format`: one field covering the whole word.
  static V unpack(const Packed &p, const std::string &format, unsigned width) {
    for (const auto &f : p.fields)
      if (f.bias_hi != 0) throw Decline("raw_packed_bias");
    if (p.fields.size() == 1 && p.fields[0].offset == 0 && p.fields[0].width == width && p.fields[0].format == format &&
        modz(p.bits, pow2(width)) == 0)
      return p.fields[0].value;
    // A bf16 encoding in the high half of a 32-bit word with zero low bits is the f32 of the same value (the
    // shl.b32 16 / and 0xffff0000 widening of bf16 to f32): exact.
    if (format == "f32" && width == 32 && p.fields.size() == 1 && p.fields[0].format == "bf16" &&
        p.fields[0].offset == 16 && p.fields[0].width == 16 && modz(p.bits, pow2(32)) == 0)
      return p.fields[0].value;
    throw Decline("raw_packed_read");
  }
  // Integer operations of the node with a packed operand (the others declined). O(fields).
  std::optional<V> packed_operation(const RawNode &n, const std::vector<V> &args) {
    bool any = false;
    for (const auto &a : args) any = any || bool(a.packed);
    if (!any) return std::nullopt;
    const std::string &name = n.name, &t = n.type;
    const unsigned w = type_width(t);
    // An operand at the operation's width (a narrower word zero-extends, a wider one is truncated).
    const auto P = [&](size_t k) {
      if (k >= args.size()) throw Decline("raw_arity");
      auto p = as_packed(args[k], w);
      if (!p) throw Decline("raw_packed_operand");
      if (p->width > w) return truncate(std::move(*p), w);
      p->width = w;
      return *p;
    };
    const auto E = [&](size_t k) {
      if (k >= args.size() || args[k].packed) throw Decline("raw_packed_operand:" + name);
      auto z = integer(args[k]);
      if (!z) throw Decline("raw_inexact_integer");
      return *z;
    };
    if (name == "Add" && args.size() == 2 && bool(args[0].packed) != bool(args[1].packed)) {
      // An f32 encoding plus a small nonnegative integer (exact or an enclosure): a rounding bias (PackedField).
      const V &word = args[0].packed ? args[0] : args[1], &other = args[0].packed ? args[1] : args[0];
      const Packed &p = *word.packed;
      if (other.is_num() && other.lo >= 0 && p.fields.size() == 1 && p.fields[0].offset == 0 && p.fields[0].width == 32 &&
          p.fields[0].format == "f32" && modz(p.bits, pow2(32)) == 0 && p.fields[0].bias_hi + other.hi < Q(pow2(16))) {
        Packed r = p;
        r.fields[0].bias_lo += other.lo;
        r.fields[0].bias_hi += other.hi;
        r.width = w;
        V v; v.packed = std::make_shared<const Packed>(std::move(r));
        return v;
      }
    }
    if (name == "BitOr" || name == "Add" || name == "BitXor") return finish(truncate(disjoint_or(P(0), P(1)), w), t);
    if (name == "BitAnd") {
      const Z m = modz(args[0].packed ? E(1) : E(0), pow2(w));
      try {
        return finish(mask(args[0].packed ? P(0) : P(1), m), t);
      } catch (const Decline &) {
        // A mask that cuts a field reads bits of an enclosure: unknown, but an unsigned x & m lies in [0, m].
        if (t[0] == 's') throw;
        return V::range(Q(0), Q(m));
      }
    }
    if (name == "Multiply" && n.attributes.find("multiply=high") == std::string::npos &&
        n.attributes.find("multiply=wide") == std::string::npos && bool(args[0].packed) != bool(args[1].packed)) {
      // A product with an exact power of two is a left shift (e.g. a bf16 encoding times 65536).
      const Z m = modz(args[0].packed ? E(1) : E(0), pow2(w));
      if (m > 0 && (m & (m - 1)) == 0) {
        const unsigned k = unsigned(boost::multiprecision::msb(m));
        return finish(shift_left(args[0].packed ? P(0) : P(1), k), t);
      }
    }
    if (name == "ShiftLeft") {
      const Z s = modz(E(1), pow2(32));
      if (s >= Z(w)) return V::num(0);
      return finish(shift_left(P(0), s.convert_to<unsigned>()), t);
    }
    if (name == "ShiftRight") {
      Packed p = P(0);
      for (const auto &f : p.fields)
        if (t[0] == 's' && f.offset + f.width >= w) throw Decline("raw_packed_signed_shift");
      const Z s = modz(E(1), pow2(32));
      if (s >= Z(w)) return V::num(0);
      return finish(shift_right(std::move(p), s.convert_to<unsigned>()), t);
    }
    if (name == "ExtractBits") {
      static const std::regex re("width=(\\d+)");
      std::smatch m;
      if (!std::regex_search(n.attributes, m, re)) throw Decline("raw_extract_width");
      const unsigned width = unsigned(std::stoul(m[1]));
      const std::string source = type_of(n.operands[0]);
      auto p = as_packed(args[0], std::max(type_width(source), 1u));
      if (!p) throw Decline("raw_packed_operand");
      Packed q = truncate(shift_right(std::move(*p), E(1).convert_to<unsigned>()), width);
      q.width = w;
      return finish(std::move(q), t);
    }
    if (name == "PtxBitExtract") {
      const unsigned pos = unsigned(modz(E(1), Z(256)).convert_to<uint64_t>()), len = unsigned(modz(E(2), Z(256)).convert_to<uint64_t>());
      if (len == 0) return V::num(0);
      if (pos >= w || pos + len > w) throw Decline("raw_packed_extract");
      Packed q = truncate(shift_right(P(0), pos), len);
      if (t[0] == 's') for (const auto &f : q.fields) if (f.offset + f.width == len) throw Decline("raw_packed_signed_extract");
      q.width = w;
      return finish(std::move(q), t);
    }
    if (name == "PtxBytePermute") {
      const unsigned control = unsigned(modz(E(2), Z(65536)).convert_to<uint64_t>());
      auto x = as_packed(args[0], 32), y = as_packed(args[1], 32);
      if (!x || !y) throw Decline("raw_packed_operand");
      return finish(byte_permute(*x, *y, control), t);
    }
    throw Decline("raw_packed_op:" + name);
  }
  V convert(V v, const std::string &conversion, std::string type) {
    static const std::regex step_re(R"(\s*(Bitcast|Convert|NumericInterpretation|ZeroExtend)([^()]*)\(\s*([^ ()]+)\s*->\s*([^ ()]+)\s*\)\s*)");
    std::stringstream ss(conversion);
    std::string part;
    while (std::getline(ss, part, ';')) {
      std::smatch m;
      if (!std::regex_match(part, m, step_re)) throw Decline("raw_conversion:" + part);
      const std::string kind = m[1], attr = m[2], src = m[3], dst = m[4];
      const bool fs = bool(float_format(src)), fd = bool(float_format(dst));
      if (v.packed) {
        // A packed word: integer reinterpretations and widths move its fields; a float view reads one back.
        if (kind == "NumericInterpretation") throw Decline("raw_numeric_interpretation");
        if (fs) throw Decline("raw_packed_conversion");
        if (fd) {
          if (kind != "Bitcast") throw Decline("raw_packed_conversion");
          v = unpack(*v.packed, dst, type_width(dst));
        } else if (dst == "pred") throw Decline("raw_packed_conversion");
        else {
          Packed p = *v.packed;
          const unsigned w = type_width(dst);
          if (w < p.width) p = truncate(std::move(p), w);
          else p.width = w;
          for (const auto &f : p.fields)
            if (dst[0] == 's' && f.offset + f.width >= w && kind == "Convert" && w > type_width(src))
              throw Decline("raw_packed_sign_extend");
          v = finish(std::move(p), dst);
        }
        type = dst;
        continue;
      }
      if (!v.defined()) return v;
      // A numeric interpretation between floating formats (a typed view of floating storage, e.g. bf16 elements
      // read as f32): the value, rounded to the destination format (exact for a widening).
      if (kind == "NumericInterpretation" && fs && fd) { v = round_to(dst, v, nullptr); type = dst; continue; }
      if (kind == "NumericInterpretation") throw Decline("raw_numeric_interpretation");
      if (kind == "ZeroExtend") {
        auto z = integer(v);
        if (!z) throw Decline("raw_inexact_bits");
        v = V::num(Q(modz(*z, pow2(type_width(src)))));
      } else if (kind == "Bitcast") {
        if (fs == fd && !fs) {
          auto z = integer(v);
          if (!z) throw Decline("raw_inexact_bits");
          v = decode_view(modz(*z, pow2(type_width(src))), type_width(dst), dst);
        } else if (!fs && fd) {
          auto z = integer(v);
          if (!z) throw Decline("raw_inexact_bits");
          v = decode_view(modz(*z, pow2(type_width(src))), type_width(dst), dst);
        } else if (fs && !fd) {
          const auto f = float_format(src);
          std::optional<Z> bits;
          if (v.exact() && v.lo != 0) bits = encode_float(v.lo, *f);
          if (bits) v = decode_view(*bits, f->width, dst);
          else if (mode_ == Mode::Floating) {
            // The bits of a value known as an enclosure (or a zero of unknown sign): a packed field.
            Packed p; p.width = type_width(dst);
            p.fields.push_back({0, f->width, src, v});
            v = finish(std::move(p), dst);
          } else throw Decline("raw_float_bits_inexact");
        } else throw Decline("raw_float_bitcast");
      } else {  // Convert
        if (src == "pred") {
        } else if (fs && fd) {
          // An exact value converts as the hardware converts it (convert_floating_constant, the importer's
          // constant-conversion rule): the same exact result on both evaluators. Otherwise, and in the cases it
          // keeps, the enclosure below.
          if (v.exact() && src != dst) {
            const auto c = convert_floating_constant(v.lo, src, dst, attr);
            if (c.outcome == ConstantConversion::folded) {
              v = c.infinity ? V::inf(c.infinity) : V::num(c.value);
              type = dst;
              continue;
            }
          }
          // .ftz: an enclosure that meets the subnormal range may also hold a flushed zero.
          if (attr.find("flush_to_zero") != std::string::npos && v.is_num())
            for (const std::string &t : {src, dst})
              if (const auto f = float_format(t); f && t == "f32") {
                const Q normal = Q(Z(1), pow2(unsigned(-f->emin)));
                if (v.lo < normal && v.hi > -normal) v = V::range(std::min(v.lo, Q(0)), std::max(v.hi, Q(0)));
              }
          if (attr.find("saturate_finite") != std::string::npos) {
            const Q largest = largest_finite(*float_format(dst));
            if (v.infinite()) v = V::num(v.k == V::PInf ? largest : -largest);
            else if (v.is_num()) v = V::range(std::max(-largest, std::min(largest, v.lo)), std::max(-largest, std::min(largest, v.hi)));
          } else if (attr.find("saturate") != std::string::npos) {
            if (v.infinite()) v = V::num(v.k == V::PInf ? 1 : 0);
            else if (v.is_num()) v = V::range(std::max(Q(0), std::min(Q(1), v.lo)), std::max(Q(0), std::min(Q(1), v.hi)));
          } else if (mode_ == Mode::Floating && v.is_num() &&
                     (attr.find("nearest") != std::string::npos || attr.find_first_not_of(' ') == std::string::npos)) {
            // A certain overflow of a round-to-nearest conversion without saturation: +-inf, or for e4m3 (no
            // infinity) NaN, as ATen's float -> float8_e4m3fn cast gives every magnitude at or above 480. An
            // enclosure that only may overflow stays unknown (round_to).
            const auto f = float_format(dst);
            const bool e4m3 = dst == "e4m3";
            const Q limit = e4m3 ? Q(480) : largest_finite(*f) + Q(pow2(unsigned(f->emax + 1 - long(f->precision)))) / 2;
            if (v.lo >= limit || v.hi <= -limit) {
              v = e4m3 ? V::nan() : V::inf(v.lo >= limit ? 1 : -1);
              type = dst;
              continue;
            }
          }
          v = round_to(dst, v, nullptr, explicit_rounding(attr));
        } else if (!fs && fd) {
          v = round_to(dst, v, nullptr, explicit_rounding(attr));
        } else if (fs && !fd) {
          if (!v.is_num()) throw Decline("raw_nonfinite_integer_conversion");
          const auto rounding = [&](const Q &q) -> Z {
            if (attr.find("nearest") != std::string::npos) {
              const Z f = floor_q(q); const Q r = q - Q(f);
              return r < Q(1, 2) ? f : r > Q(1, 2) ? f + 1 : (f % 2 == 0 ? f : f + 1);
            }
            if (attr.find("negative") != std::string::npos) return floor_q(q);
            if (attr.find("positive") != std::string::npos) return ceil_q(q);
            return q < 0 ? ceil_q(q) : floor_q(q);
          };
          Q lo = Q(rounding(v.lo)), hi = Q(rounding(v.hi));
          const unsigned w = type_width(dst);
          const Q low = dst[0] == 's' ? -Q(pow2(w - 1)) : Q(0), high = dst[0] == 's' ? Q(pow2(w - 1) - 1) : Q(pow2(w) - 1);
          if (attr.find("saturate") != std::string::npos) { lo = std::max(low, std::min(high, lo)); hi = std::max(low, std::min(high, hi)); }
          else if (lo < low || hi > high) throw Decline("raw_integer_conversion_range");
          v = lo == hi ? V::num(lo) : V::range(lo, hi);
        } else {
          auto z = integer(v);
          if (!z) {
            if (!v.is_num()) throw Decline("raw_inexact_bits");
            // A widening of an interval keeps it; any narrowing needs exact bits.
            if (type_width(dst) >= type_width(src)) { type = dst; continue; }
            throw Decline("raw_inexact_bits");
          }
          const unsigned w = type_width(dst);
          Z r = dst == "pred" ? Z(*z != 0) : modz(*z, pow2(w));
          if (dst[0] == 's' && r >= pow2(w - 1)) r -= pow2(w);
          v = V::num(Q(r));
        }
      }
      type = dst;
    }
    return v;
  }
  V literal(const RawNode &n) {
    const std::string &s = n.name, &t = n.type;
    if (s == "-inf" || s == "-infinity" || s == "-Infinity") return V::inf(-1);
    if (s == "inf" || s == "+inf" || s == "infinity" || s == "Infinity") return V::inf(1);
    if (t == "pred" && (s == "true" || s == "false")) return V::num(s == "true" ? 1 : 0);
    if (s == "nan" || s == "NaN" || s == "-nan") return V::undef();
    try {
      Q q;
      if (t == "f32" || t == "f64") {
        if (t == "f32") {
          float f = 0;
          const auto r = sentryward::equivalence::floatFromChars(s.data(), s.data() + s.size(), f);
          if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || !std::isfinite(f)) return V::undef();
          q = ieee_value(std::bit_cast<uint32_t>(f), 32, 23);
        } else {
          double f = 0;
          const auto r = sentryward::equivalence::floatFromChars(s.data(), s.data() + s.size(), f);
          if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || !std::isfinite(f)) return V::undef();
          q = ieee_value(std::bit_cast<uint64_t>(f), 64, 52);
        }
      } else if (s.starts_with("0x") || s.starts_with("0X")) q = Q(Z(s));
      else q = decimal(s);
      if (t == "pred") return V::num(q == 0 ? 0 : 1);
      if (integer_type(t)) {
        const unsigned w = type_width(t);
        Z v = modz(q.numerator() / q.denominator(), pow2(w));
        if (t[0] == 's' && v >= pow2(w - 1)) v -= pow2(w);
        return V::num(Q(v));
      }
      return V::num(q);
    } catch (...) {
      return V::undef();
    }
  }
  Z exact(const Edge &e, unsigned depth) {
    auto z = integer(edge(e, depth));
    if (!z) throw Decline("raw_inexact_integer");
    return *z;
  }
  Z wrap(const Z &v, const std::string &t) {
    const unsigned w = type_width(t);
    if (t == "pred") return Z(v != 0);
    Z r = modz(v, pow2(w));
    if (t[0] == 's' && r >= pow2(w - 1)) r -= pow2(w);
    return r;
  }
  V compute(const RawNode &n, unsigned depth) {
    if (n.kind == "Constant") return literal(n);
    if (n.kind == "InputParameter") {
      if (s_.inputs->contains("parameter_constants") && (*s_.inputs)["parameter_constants"].contains(n.name)) {
        RawNode c;
        c.kind = "Constant";
        c.name = (*s_.inputs)["parameter_constants"][n.name]["literal"].get<std::string>();
        c.type = (*s_.inputs)["parameter_constants"][n.name]["type"].get<std::string>();
        return literal(c);
      }
      throw Decline("raw_parameter");
    }
    if (n.kind == "InitialCell" || n.kind == "InputValue") {
      if (n.operands.size() != 1) throw Decline("raw_input_arity");
      const Z address = exact(n.operands[0], depth);
      const auto located = inputs_.side_layout(s_.side, n.name);
      if (!located) throw Decline("raw_input_unmapped:" + n.name);
      const auto &[shared, layout] = *located;
      auto *in = inputs_.input(shared);
      if (!in) throw Decline("raw_input_unmapped:" + n.name);
      const unsigned width = n.type == "pred" ? 8 : type_width(n.type);
      if (width == 0 || width % 8) throw Decline("raw_input_width");
      Z word = 0;
      for (unsigned k = 0; k < width / 8; ++k) {
        const auto at = InputModel::locate(layout, address + k);
        if (!at) throw Decline("raw_input_outside");
        const std::string storage = in->storage.empty() ? n.type : in->storage;
        const auto bits = inputs_.bits(input_mode_, shared, at->first, storage);
        if (!bits) throw Decline("input_not_drawable:" + shared);
        word += modz(floorz(*bits, pow2(8 * at->second)), Z(256)) * pow2(8 * k);
      }
      if (n.type == "pred") return V::num(word != 0 ? 1 : 0);
      const V v = decode_view(word, width, n.type);
      if (!v.defined()) throw Decline("raw_input_decode");
      return v;
    }
    if (n.kind == "Fold") {
      if (n.operands.size() != 2) throw Decline("raw_fold_arity");
      V acc = edge(n.operands[0], depth);
      const bool sum = n.reducer == "Sum", max = n.reducer == "Max", min = n.reducer == "Min";
      if (!sum && !max && !min) throw Decline("raw_fold_" + n.reducer);
      const size_t d = layers_.size();
      layers_.emplace_back();
      auto saved = env_.find(n.level) != env_.end() ? std::optional<Binding>(env_[n.level]) : std::nullopt;
      Q magnitude = 0;
      for (uint64_t k = 0; k < n.count; ++k) {
        tick();
        env_[n.level] = {Z(k), d};
        entries_ -= layers_[d].size();
        layers_[d].clear();
        const V e = edge(n.operands[1], depth);
        if (sum) {
          acc = add(acc, e);
          if (e.is_num()) magnitude += std::max(e.lo < 0 ? -e.lo : e.lo, e.hi < 0 ? -e.hi : e.hi);
        } else if (max) acc = maximum(acc, e);
        else acc = scale(Q(-1), maximum(scale(Q(-1), acc), scale(Q(-1), e)));
        if (!acc.defined()) break;
      }
      entries_ -= layers_[d].size();
      layers_.pop_back();
      if (saved) env_[n.level] = *saved; else env_.erase(n.level);
      if (sum && mode_ == Mode::Floating && acc.is_num()) {
        if (const auto f = float_format(n.type)) {
          // Any summation order: |error| <= (n + 1) u sum|x_i|. The reference (PyTorch) accumulates half
          // types in f32; the kernel side's fold may be a tensor-core accumulation (2 ulps per step).
          const unsigned p = !s_.kernel && f->precision < 24 ? 24u : f->precision;
          const Q u = Q(Z(s_.kernel ? 2 : 1), pow2(p));
          const Q err = Q(Z(n.count + 1)) * u * magnitude;
          acc = round_to(n.type, V::range(acc.lo - err, acc.hi + err), nullptr);
        }
      }
      return acc;
    }
    if (n.kind != "Operation") throw Decline("raw_kind:" + n.kind);
    const std::string &name = n.name, &t = n.type;
    const auto &es = n.operands;
    const bool integer_result = integer_type(t) || t == "pred";
    const auto arg = [&](size_t k) { if (k >= es.size()) throw Decline("raw_arity"); return edge(es[k], depth); };
    if (name == "Select") {
      const int c = truth(arg(0));
      if (c < 0) return V::undef();
      if (c == 1) return arg(1);
      if (c == 0) return arg(2);
      return hull(arg(1), arg(2));
    }
    static const std::map<std::string, std::string> cmp{{"Less", "lt"}, {"LessEqual", "le"}, {"Greater", "gt"},
        {"GreaterEqual", "ge"}, {"Equal", "eq"}, {"NotEqual", "ne"}};
    if (name == "Compare" || cmp.contains(name)) {
      std::string p;
      if (name == "Compare") {
        static const std::regex re("predicate=(\\w+)");
        std::smatch m;
        if (!std::regex_search(n.attributes, m, re)) throw Decline("raw_compare_predicate");
        p = m[1];
        if (p == "ordered") return V::num(1);
        if (p == "unordered") return V::num(0);
      } else p = cmp.at(name);
      return compare(p, arg(0), arg(1));
    }
    if (integer_result && t != "pred" && mode_ == Mode::Floating) {
      std::vector<V> evaluated;
      evaluated.reserve(es.size());
      for (size_t k = 0; k < es.size(); ++k) evaluated.push_back(arg(k));
      if (auto r = packed_operation(n, evaluated)) return *r;
    }
    if (integer_result && t != "pred") {
      const unsigned w = type_width(t);
      const auto ex = [&](size_t k) { auto z = integer(arg(k)); if (!z) throw Decline("raw_inexact_integer"); return *z; };
      if (name == "Add") return V::num(Q(wrap(ex(0) + ex(1), t)));
      if (name == "Subtract") return V::num(Q(wrap(ex(0) - ex(1), t)));
      if (name == "Multiply") {
        const Z x = ex(0), y = ex(1);
        if (n.attributes.find("multiply=high") != std::string::npos) return V::num(Q(wrap(floorz(x * y, pow2(w)), t)));
        if (n.attributes.find("multiply=wide") != std::string::npos) return V::num(Q(x * y));
        return V::num(Q(wrap(x * y, t)));
      }
      if (name == "PtxMultiplyAdd") {
        if (n.attributes.find(".lo.") == std::string::npos) throw Decline("raw_mad_mode");
        return V::num(Q(wrap(ex(0) * ex(1) + ex(2), t)));
      }
      if (name == "Negate") return V::num(Q(wrap(-ex(0), t)));
      if (name == "Absolute") { const Z x = ex(0); return V::num(Q(wrap(x < 0 ? Z(-x) : x, t))); }
      if (name == "Minimum") return V::num(Q(std::min(ex(0), ex(1))));
      if (name == "Maximum") return V::num(Q(std::max(ex(0), ex(1))));
      if (name == "Divide" || name == "Remainder") {
        const Z x = ex(0), y = ex(1);
        if (y == 0) return V::undef();
        Z q = x / y;  // truncation (cpp_int divides toward zero)
        return V::num(Q(wrap(name == "Divide" ? q : Z(x - q * y), t)));
      }
      if (name == "FloorDivide" || name == "Modulo") {
        const Z x = ex(0), y = ex(1);
        if (y == 0) return V::undef();
        const Z q = floorz(x, y);
        return V::num(Q(wrap(name == "FloorDivide" ? q : Z(x - q * y), t)));
      }
      if (name == "BitAnd" || name == "BitOr" || name == "BitXor") {
        const Z x = modz(ex(0), pow2(w)), y = modz(ex(1), pow2(w));
        return V::num(Q(wrap(name == "BitAnd" ? Z(x & y) : name == "BitOr" ? Z(x | y) : Z(x ^ y), t)));
      }
      if (name == "BitNot") return V::num(Q(wrap(pow2(w) - 1 - modz(ex(0), pow2(w)), t)));
      if (name == "ShiftLeft") {
        const Z s = modz(ex(1), pow2(32));
        if (s >= Z(w)) return V::num(0);
        return V::num(Q(wrap(modz(ex(0), pow2(w)) * pow2(s.convert_to<unsigned>()), t)));
      }
      if (name == "ShiftRight") {
        Z x = modz(ex(0), pow2(w));
        if (t[0] == 's' && x >= pow2(w - 1)) x -= pow2(w);
        const Z s = modz(ex(1), pow2(32));
        const unsigned amount = s >= Z(w) ? w : s.convert_to<unsigned>();
        if (amount >= w) return V::num(Q(t[0] == 's' ? floorz(x, pow2(w)) : Z(0)));
        return V::num(Q(wrap(floorz(x, pow2(amount)), t)));
      }
      if (name == "ExtractBits") {
        static const std::regex re("width=(\\d+)");
        std::smatch m;
        if (!std::regex_search(n.attributes, m, re)) throw Decline("raw_extract_width");
        const unsigned width = unsigned(std::stoul(m[1]));
        const Z x = ex(0), off = ex(1);
        const std::string source = type_of(es[0]);
        Z storage = modz(x, pow2(std::max(type_width(source), 1u)));
        return V::num(Q(wrap(modz(floorz(storage, pow2(off.convert_to<unsigned>())), pow2(width)), t)));
      }
      if (name == "PtxBitExtract") {
        const Z x = modz(ex(0), pow2(w));
        const unsigned pos = unsigned(modz(ex(1), Z(256)).convert_to<uint64_t>()), len = unsigned(modz(ex(2), Z(256)).convert_to<uint64_t>());
        if (len == 0) return V::num(0);
        if (pos >= w) return V::num(Q(t[0] == 's' && x >= pow2(w - 1) ? Z(-1) : Z(0)));
        const unsigned field = std::min(len, w - pos);
        Z bits = modz(floorz(x, pow2(pos)), pow2(field));
        if (t[0] == 's' && bits >= pow2(field - 1)) bits -= pow2(field);
        return V::num(Q(wrap(bits, t)));
      }
      if (name == "PtxBytePermute") {
        const Z x = modz(ex(0), pow2(32)), y = modz(ex(1), pow2(32));
        const unsigned control = unsigned(modz(ex(2), Z(65536)).convert_to<uint64_t>());
        const Z both = x + y * pow2(32);
        Z r = 0;
        for (unsigned i = 0; i < 4; ++i) {
          const unsigned sel = (control >> (4 * i)) & 15, lane = sel & 7;
          Z byte = modz(floorz(both, pow2(8 * lane)), Z(256));
          if (sel & 8) byte = byte >= 128 ? Z(255) : Z(0);
          r += byte * pow2(8 * i);
        }
        return V::num(Q(wrap(r, t)));
      }
      if (name == "Select") return V::undef();
      throw Decline("raw_op:" + name + ":" + t);
    }
    if (t == "pred") {
      const auto ex = [&](size_t k) { auto z = integer(arg(k)); if (!z) throw Decline("raw_inexact_predicate"); return *z != 0; };
      if (name == "BitAnd") return V::num(ex(0) && ex(1) ? 1 : 0);
      if (name == "BitOr") return V::num(ex(0) || ex(1) ? 1 : 0);
      if (name == "BitXor") return V::num(ex(0) != ex(1) ? 1 : 0);
      if (name == "BitNot" || name == "PtxLogicalNot") return V::num(ex(0) ? 0 : 1);
      throw Decline("raw_op:" + name + ":pred");
    }
    if (name == "ExtractBits" && float_format(t)) {
      // A floating field of a wider word, e.g. one f32 lane of a b64 pair (mov.b64 {lo, hi} of a packed constant
      // such as (-inf, -inf)): the field's bits read as the node's type. Exact bits, or
      // a packed word whose field covers the extracted bits exactly (floating mode); anything else declines.
      static const std::regex re("width=(\\d+)");
      std::smatch m;
      if (!std::regex_search(n.attributes, m, re)) throw Decline("raw_extract_width");
      const unsigned width = unsigned(std::stoul(m[1]));
      const auto f = float_format(t);
      if (width != f->width) throw Decline("raw_extract_float_width");
      const V x = arg(0);
      const Z offset = exact(es[1], depth);
      if (offset < 0 || offset > Z(4096)) throw Decline("raw_extract_offset");
      if (x.packed) {
        Packed q = truncate(shift_right(*x.packed, offset.convert_to<unsigned>()), width);
        return unpack(q, t, width);
      }
      const auto z = integer(x);
      if (!z) throw Decline("raw_inexact_bits");
      const unsigned source = std::max(type_width(type_of(es[0])), 1u);
      return decode_view(modz(floorz(modz(*z, pow2(source)), pow2(offset.convert_to<unsigned>())), pow2(width)), width, t);
    }
    // Floating operations: the exact result, then the floating rounding of the node's type.
    V r;
    if (name == "Add") r = add(arg(0), arg(1));
    else if (name == "Subtract") r = add(arg(0), scale(Q(-1), arg(1)));
    else if (name == "Multiply") r = mul(arg(0), arg(1));
    else if (name == "Divide") r = mul(arg(0), recip(arg(1)));
    else if (name == "Fma") r = add(mul(arg(0), arg(1)), arg(2));
    else if (name == "Negate") r = scale(Q(-1), arg(0));
    else if (name == "Absolute") {
      const V x = arg(0);
      r = x.infinite() ? V::inf(1) : !x.is_num() ? x : x.lo >= 0 ? x : x.hi <= 0 ? scale(Q(-1), x)
                                                                    : V::range(Q(0), std::max(-x.lo, x.hi));
    } else if (name == "Maximum" || name == "Minimum") {
      // PTX max/min (and fmaxf/fminf): a NaN operand is ignored unless .NaN propagates it (PyTorch's maximum and
      // clamp spell propagate_nan).
      V x = arg(0), y = arg(1);
      const bool propagate = n.attributes.find("propagate_nan") != std::string::npos;
      if (x.is_nan() || y.is_nan()) {
        if (propagate || (x.is_nan() && y.is_nan())) return V::nan();
        return x.is_nan() ? y : x;
      }
      r = name == "Maximum" ? maximum(x, y) : scale(Q(-1), maximum(scale(Q(-1), x), scale(Q(-1), y)));
    }
    else if (name == "Exp" || name == "Exp2" || name == "PtxExp2") {
      const V x = arg(0);
      // Special values, exact for the approximate forms too: PTX ISA ex2 (also
      // .approx.ftz): ex2(+-0) = +1, ex2(-Inf) = +0; CUDA math expf / exp2f: exp(+-0) = 1, exp(-inf) = +0.
      if (mode_ == Mode::Floating && x.exact() && x.lo == 0) return V::num(1);
      if (mode_ == Mode::Floating && x.k == V::NInf) return V::num(0);
      r = exp_v(x, name != "Exp");
    }
    else if (name == "Log") r = log_v(arg(0), false);
    else if (name == "Log2" || name == "PtxLog2") r = log_v(arg(0), true);
    else if (name == "Sqrt" || name == "PtxSqrt") r = sqrt_v(arg(0), false);
    else if (name == "Rsqrt" || name == "PtxReciprocalSqrt") r = sqrt_v(arg(0), true);
    else if (name == "Reciprocal" || name == "PtxReciprocal") r = recip(arg(0));
    else if (name == "Sin" || name == "PtxSin") r = trig_v(arg(0), false);
    else if (name == "Cos" || name == "PtxCos") r = trig_v(arg(0), true);
    else if (name == "Tanh" || name == "PtxTanh") r = tanh_v(arg(0));
    else if (name == "Erf") r = erf_v(arg(0));
    else if (name == "Asin") r = asin_v(arg(0));
    else if (name == "Power") r = power_v(arg(0), arg(1));
    else if (name == "Floor" || name == "Ceil" || name == "Trunc" || name == "Round" || name == "PtxRoundIntegral") {
      const V x = arg(0);
      char m = name == "Floor" ? 'm' : name == "Ceil" ? 'p' : name == "Trunc" ? 'z' : 'n';
      if (name == "PtxRoundIntegral") {
        const auto &attr = n.attributes;
        m = attr.find(".rni") != std::string::npos ? 'n' : attr.find(".rzi") != std::string::npos ? 'z'
          : attr.find(".rmi") != std::string::npos ? 'm' : attr.find(".rpi") != std::string::npos ? 'p' : 0;
        if (!m) throw Decline("raw_rounding_mode");
      }
      if (!x.is_num()) return x;
      const auto f = [m](const Q &q) -> Z {
        if (m == 'm') return floor_q(q);
        if (m == 'p') return ceil_q(q);
        if (m == 'z') return q < 0 ? ceil_q(q) : floor_q(q);
        const Z fl = floor_q(q); const Q rr = q - Q(fl);
        return rr < Q(1, 2) ? fl : rr > Q(1, 2) ? fl + 1 : (fl % 2 == 0 ? fl : fl + 1);
      };
      const Z lo = f(x.lo), hi = f(x.hi);
      return lo == hi ? V::num(Q(lo)) : V::range(Q(lo), Q(hi));
    } else throw Decline("raw_op:" + name + ":" + t);
    return round_to(t, r, &n);
  }
};

}  // namespace rg::cex
