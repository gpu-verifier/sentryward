#pragma once
// Free functions of the Importer's part headers (importer_*.hpp) that hold no Importer state, and the
// declarations of the ones over an Importer that a part header uses before the header defining them.
// Included by importer.hpp before struct Importer, so every part header sees all of them.
#include "core.hpp"
#include "input.hpp"
#include "import_types.hpp"
#include "log_ratio_rounding.hpp"
#include "sentryward/scalar_fold/graph.h"
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace rg {

// The exact range of x over every point of its free coordinates, when x depends on at most two
// bounded integer coordinates (var nodes, e.g. a family's output coordinate) whose domain has at
// most enumerated_range_points points, and on nothing else: x is evaluated exactly (rational
// arithmetic, node by node with each node's own semantics) at every point. Any node that is not a
// constant or coordinate and has no listed semantics (an input read, a fold, an infinity) makes the
// range unknown, as does exceeding enumerated_range_work node evaluations for one offset or the
// importer's remaining budget (`budget`, decremented by the evaluations spent). Interval arithmetic
// loses the correlation of one coordinate across terms (|j| - |j - (n - 1)| - j, or a rounded
// product of a coordinate and a constant scale under a clamp); this is the exact range instead.
// O(points * nodes of x).
constexpr size_t enumerated_range_points = 4096, enumerated_range_work = size_t(1) << 20;
// exact_points (a second pass after this one fails): every node is evaluated from its operands' exact
// values at the point whatever its Facts (rational operands give a finite value of each listed semantics), an add_raw
// is its sum, and ceil /
// floor / comparison with zero of a log monomial are decided exactly (log_ratio_point), so an arm a Select does not take
// at the point (e.g. a logarithm of 0 in a bucket formula guarded by r >= 8) is never evaluated.
inline std::optional<std::pair<Q,Q>> enumerated_range(Arena &a, Id x, uint64_t &budget, bool exact_points = false) {
  const std::vector<Id> free = a.nodes[x].free;
  if (free.empty() || free.size() > 2) return {};
  std::vector<std::pair<Z,Z>> domains;
  Z points = 1;
  for (Id v : free) {
    const auto &n = a.nodes[v];
    if (n.op != "var" || !n.bounds) return {};
    const Z lo = -floorq(-n.bounds->first), hi = floorq(n.bounds->second);
    if (lo > hi) return {};
    points *= hi - lo + 1;
    if (points > Z(sentryward::work_bounds::RouteBound(enumerated_range_points))) { sentryward::work_bounds::Hit(); return {}; }
    domains.emplace_back(lo, hi);
  }
  size_t work = 0;
  const size_t limit = std::min<uint64_t>(sentryward::work_bounds::RouteBound(enumerated_range_work), budget);
  struct Spend { uint64_t &budget; size_t &work; ~Spend() { budget -= std::min<uint64_t>(budget, work); } } spend{budget, work};
  std::unordered_map<Id, Q> memo;
  const auto integer = [](const Q &q) { return q.denominator() == 1; };
  std::function<std::optional<Q>(Id, unsigned)> eval = [&](Id id, unsigned depth) -> std::optional<Q> {
    if (auto it = memo.find(id); it != memo.end()) return it->second;
    if (++work > limit) { sentryward::work_bounds::Hit(); return {}; }
    if (sentryward::work_bounds::DeeperThan(depth, 256u)) return {};
    a.check();
    // Copy the fields: nothing below interns, but keep the node read local.
    const auto &n = a.nodes[id];
    const std::string op = n.op;
    const std::vector<Id> args = n.args;
    const std::vector<Q> data = n.data;
    const std::string tag = n.tag;
    if (op == "const") return data[0];
    if (exact_points && (op == "ceil" || op == "floor" || op == "compare"))
      if (const auto v = log_ratio_point(a, op, tag, args, [&](Id y) { return eval(y, depth + 1); })) {
        memo.emplace(id, *v);
        return v;
      }
    if (op == "var" || n.free.empty() || (!exact_points && !n.facts.finite)) return {};
    std::vector<Q> xs;
    if (op != "select") {
      for (Id arg : args) {
        auto v = eval(arg, depth + 1);
        if (!v) return {};
        xs.push_back(*v);
      }
    }
    std::optional<Q> out;
    const auto natural = [&](size_t i) -> std::optional<unsigned> {
      if (i >= data.size() || !integer(data[i]) || data[i] < 0 || data[i] > 256) return {};
      return data[i].numerator().convert_to<unsigned>();
    };
    // add_raw (an unnormalized sum, the same value sum data[i] x_i) in the exact-point pass only.
    if ((op == "add" || (exact_points && op == "add_raw")) && xs.size() == data.size()) {
      Q s(0);
      for (size_t i = 0; i < xs.size(); ++i) s += data[i] * xs[i];
      out = s;
    } else if (op == "mul" && data.size() == 1) {
      Q p = data[0];
      for (const Q &v : xs) p *= v;
      out = p;
    } else if ((op == "idiv" || op == "imod") && xs.size() == 1 && data.size() == 1 && integer(data[0]) && data[0] > 0) {
      const Z q = floorq(xs[0] / data[0]);
      out = op == "idiv" ? Q(q) : xs[0] - data[0] * Q(q);
    } else if (op == "max" && !xs.empty()) {
      out = *std::max_element(xs.begin(), xs.end());
    } else if (op == "clamp" && xs.size() == 1 && data.size() == 2) {
      out = std::min(std::max(xs[0], data[0]), data[1]);
    } else if (op == "abs" && xs.size() == 1) {
      out = xs[0] < 0 ? -xs[0] : xs[0];
    } else if (op == "ceil" && xs.size() == 1) {
      out = Q(-floorq(-xs[0]));
    } else if (op == "floor" && xs.size() == 1) {
      out = Q(floorq(xs[0]));
    } else if (op == "round_even" && xs.size() == 1) {
      const Z f = floorq(xs[0]);
      const Q r = xs[0] - Q(f);
      out = Q(r > Q(1, 2) || (r == Q(1, 2) && modz(f, 2) != 0) ? f + 1 : f);
    } else if (op == "recip" && xs.size() == 1 && xs[0] != 0) {
      out = 1 / xs[0];
    } else if (op == "compare" && xs.size() == 2) {
      const Q &l = xs[0], &r = xs[1];
      std::optional<bool> truth;
      if (tag == "eq") truth = l == r; else if (tag == "ne") truth = l != r;
      else if (tag == "lt") truth = l < r; else if (tag == "le") truth = l <= r;
      else if (tag == "gt") truth = l > r; else if (tag == "ge") truth = l >= r;
      if (truth) out = Q(*truth ? 1 : 0);
    } else if (op == "select" && args.size() == 3) {
      const auto condition = eval(args[0], depth + 1);
      if (condition) out = eval(args[*condition != 0 ? 1 : 2], depth + 1);
    } else if ((op == "word" || op == "signed") && xs.size() == 1 && integer(xs[0])) {
      if (const auto w = natural(0); w && *w > 0) {
        const Z m = modz(xs[0].numerator(), pow2(*w));
        out = Q(op == "signed" && m >= pow2(*w - 1) ? Z(m - pow2(*w)) : m);
      }
    } else if (op == "extractbits" && xs.size() == 1 && integer(xs[0])) {
      if (const auto lo = natural(0), count = natural(1); lo && count)
        out = Q(modz(floorz(xs[0].numerator(), pow2(*lo)), pow2(*count)));
    } else if (op == "word_shr" && xs.size() == 2 && data.size() == 2 && integer(xs[0]) && integer(xs[1]) && xs[1] >= 0) {
      if (const auto w = natural(0)) {
        const unsigned s = xs[1] >= Q(*w) ? *w : xs[1].numerator().convert_to<unsigned>();
        out = Q(floorz(xs[0].numerator(), pow2(s)));
      }
    }
    if (out) memo.emplace(id, *out);
    return out;
  };
  std::optional<std::pair<Q,Q>> range;
  std::vector<Z> point;
  for (const auto &d : domains) point.push_back(d.first);
  for (bool more = true; more;) {
    memo.clear();
    for (size_t i = 0; i < free.size(); ++i) memo.emplace(free[i], Q(point[i]));
    const auto v = eval(x, 0);
    if (!v) return {};
    range = range ? std::pair(std::min(range->first, *v), std::max(range->second, *v)) : std::pair(*v, *v);
    more = false;
    for (size_t i = 0; i < point.size(); ++i) {
      if (point[i] < domains[i].second) { ++point[i]; more = true; break; }
      point[i] = domains[i].first;
    }
  }
  return range;
}

// The two's-complement value of a w-bit field b in [0, 2^w): b - 2^w * floor(b / 2^(w-1)), the
// quotient being the sign bit (0 below 2^(w-1), 1 from it on). This is the form the Arena gives the
// spelling (b ^ 2^(w-1)) - 2^(w-1) (Arena::bitxor toggles the top bit as b + m - 2m floor(b / m)), so
// the three spellings below meet in one node. Exact on [0, 2^w). O(1).
inline Id twos_complement_value(Arena &a, Id b, unsigned w) {
  ++a.stats["twos_complement_decodes"];
  return a.sub(b, a.mul({a.constant(Q(pow2(w))), a.idiv(b, pow2(w - 1))}));
}

// Rule (two's-complement decode): for an integer b in [0, 2^w) the selection
// select([b < 2^(w-1)], b, b - 2^w) (the test spelled b <= 2^(w-1) - 1 too, or its complement
// b >= 2^(w-1) / b > 2^(w-1) - 1 with the arms swapped) is the signed reading of the w-bit field b:
// b below 2^(w-1), b - 2^w from 2^(w-1) on, i.e. twos_complement_value(b, w). A reference decodes a raw
// byte (the capture has no int8 type) or a nibble as `where(b >= 2^(w-1), b - 2^w, b)`; the kernel's
// s8 element read is the same value of its byte (below). Exact: the two values agree at every b in
// [0, 2^w). O(1); nullopt for any other select.
inline std::optional<Id> twos_complement_select(Arena &a, Id p, Id yes, Id no) {
  const auto &c = a.nodes[p];
  if (c.op != "compare" || c.args.size() != 2 || !c.data.empty()) return {};
  std::string op = c.tag;
  Id v = c.args[0];
  auto k = a.value(c.args[1]);
  if (!k) { k = a.value(c.args[0]); v = c.args[1]; op = Arena::reverse_comparison(op); }
  if (!k || k->denominator() != 1) return {};
  // The test as [v < T] with the arm taken below T.
  Z threshold; Id low, high;
  if (op == "lt") { threshold = k->numerator(); low = yes; high = no; }
  else if (op == "le") { threshold = k->numerator() + 1; low = yes; high = no; }
  else if (op == "ge") { threshold = k->numerator(); low = no; high = yes; }
  else if (op == "gt") { threshold = k->numerator() + 1; low = no; high = yes; }
  else return {};
  if (threshold < 1 || (threshold & (threshold - 1)) != 0) return {};
  unsigned w = 1;
  for (Z t = threshold; t > 1; t >>= 1) ++w;
  // Only fields of at most 16 bits (bytes, nibbles: the widths of the s8 element reads and the shifted-field rule,
  // whose reads take this form). A 32- or 64-bit word keeps Arena::select's rule (signed reinterpretation,
  // signed_word(v, w)), the form the kernel's typed 32/64-bit reinterpretation of the same word takes; so each width
  // has one owner and both spellings of either side meet.
  if (w > 16 || low != v) return {};
  const auto &n = a.nodes[v];
  if (!n.facts.finite || !n.bounds || n.bounds->first < 0 || n.bounds->second >= Q(pow2(w)) ||
      !a.known_bits(v).integer)
    return {};
  if (high != a.sub(v, a.constant(Q(pow2(w))))) return {};
  ++a.stats["twos_complement_select_decodes"];
  return twos_complement_value(a, v, w);
}

// The largest finite magnitude of the FP8/FP6/FP4, bf16 or f16 format `dst` when `attr` is cvt.rn.satfinite's
// conversion attributes (PTX ISA, cvt; OCP MX formats): e4m3 448, e5m2 57344, e3m2 28, e2m3 7.5, e2m1 6.
// Nothing for other modes or formats.
inline std::optional<Q> saturation_maximum(const std::string &attr, const std::string &dst) {
  if (attr != " rounding=nearest-even saturate_finite ") return std::nullopt;
  if (dst == "e4m3") return Q(448);
  if (dst == "e5m2") return Q(57344);
  if (dst == "e3m2") return Q(28);
  if (dst == "e2m3") return Q(15, 2);
  if (dst == "e2m1") return Q(6);
  // bf16 and f16 (cvt.rn.satfinite.bf16x2.f32 / f16x2.f32): the same clamp to the largest
  // finite magnitude as the FP8 formats above (PTX ISA, cvt .satfinite), BF16_MAX = (2^8 - 1) 2^120 and
  // F16_MAX = 65504.
  if (dst == "bf16") return Q(Z(255) * pow2(120));
  if (dst == "f16") return Q(65504);
  return std::nullopt;
}

// The parsed steps of an edge conversion string (Importer::conversion_steps).
struct ConversionStep {
  std::string part;                      // the step as split from the string
  bool zero_extend = false;              // matches the ZeroExtend form: src, dst are its types
  bool parsed = false;                   // matches the general step form: kind, attr, src, dst
  std::string kind, attr, src, dst;
};
struct ConversionSteps {
  std::vector<ConversionStep> steps;
  uint64_t round_trips = 0;              // bit round trips through a scale format removed (rule below)
};

// The parse of `conv` for Importer::edge_conversion: a pure function of the string, so a per-thread
// table of the distinct strings answers repeats (`hit`; a parse is several regex matches per step).
// The table is bounded by count and cleared when full (a cleared entry is only parsed again); an entry
// is shared, so a caller's steps outlive a clear. A parse that throws (a type width in the rule below) is
// not kept; `partial` is then its round trips counted before the throw, which the caller still records.
// O(|conv|) per lookup; O(steps x regex) per new string.
inline std::shared_ptr<const ConversionSteps> conversion_steps(const std::string &conv, bool &hit, uint64_t &partial) {
  thread_local std::unordered_map<std::string, std::shared_ptr<const ConversionSteps>> table;
  hit = false;
  if (auto it = table.find(conv); it != table.end()) {
    hit = true;
    return it->second;
  }
  auto out = std::make_shared<ConversionSteps>();
  static const std::regex re(
      R"(\s*(Bitcast|Convert|NumericInterpretation)([^()]*)\(\s*([^ ()]+)\s*->\s*([^ ()]+)\s*\)\s*)");
  // Rule (bit round trip through a scale format): Bitcast(A -> T); Bitcast(T -> B) with T = e8m0 / ue8m0 and A, B
  // of T's width is Bitcast(A -> B), and nothing when A = B: a bitcast keeps the bit pattern, so the pair only
  // retypes the bits (e.g. a computed UE8M0 scale byte stored to a u8 output). The pair alone would be refused
  // (a raw E8M0 bitcast); a pair with any other step between, or a decode of T, is unchanged. Exact. O(steps).
  std::string merged;
  const std::string *steps = &conv;
  if (conv.find("8m0") != std::string::npos) try {
    static const std::regex pure_bitcast(R"(\s*Bitcast\(\s*([^ ()]+)\s*->\s*([^ ()]+)\s*\)\s*)");
    std::vector<std::string> parts;
    std::stringstream split(conv);
    for (std::string part; std::getline(split, part, ';');) parts.push_back(part);
    std::vector<std::string> kept;
    bool changed = false;
    for (size_t j = 0; j < parts.size(); ++j) {
      std::smatch first, second;
      if (j + 1 < parts.size() && std::regex_match(parts[j], first, pure_bitcast) &&
          std::regex_match(parts[j + 1], second, pure_bitcast) && first[2] == second[1] &&
          (first[2] == "e8m0" || first[2] == "ue8m0") && width(first[1]) == width(first[2]) &&
          width(second[2]) == width(first[2]) && first[1] != "e8m0" && first[1] != "ue8m0" &&
          second[2] != "e8m0" && second[2] != "ue8m0") {
        if (first[1] != second[2]) kept.push_back("Bitcast(" + first[1].str() + " -> " + second[2].str() + ")");
        ++j;
        changed = true;
        ++out->round_trips;
        continue;
      }
      kept.push_back(parts[j]);
    }
    if (changed) {
      for (size_t j = 0; j < kept.size(); ++j) merged += (j ? ";" : "") + kept[j];
      steps = &merged;
    }
  } catch (...) {
    partial = out->round_trips;
    throw;
  }
  std::stringstream ss(*steps);
  std::string part;
  static const std::regex zero_extend(R"(\s*ZeroExtend\(\s*([bu][0-9]+)\s*->\s*([bus][0-9]+)\s*\)\s*)");
  while (std::getline(ss, part, ';')) {
    ConversionStep step;
    step.part = part;
    // The two forms exclude each other (ZeroExtend vs Bitcast, Convert, NumericInterpretation).
    if (std::smatch m; std::regex_match(part, m, zero_extend)) {
      step.zero_extend = true;
      step.src = m[1];
      step.dst = m[2];
    } else if (std::regex_match(part, m, re)) {
      step.parsed = true;
      step.kind = m[1];
      step.attr = m[2];
      step.src = m[3];
      step.dst = m[4];
    }
    out->steps.push_back(std::move(step));
  }
  if (table.size() >= (size_t(1) << 14)) table.clear();
  return table.emplace(conv, std::move(out)).first->second;
}

// Whether raw node n is the image of a rounding PTX instruction for the hardware value sets (importer_hardware.hpp):
// any instruction image except a div.approx's or rcp.approx's Multiply and Reciprocal, which are
// exact real operations and keep the treatment of an unmarked node. (ex2.approx keeps its own Exp2 rule in node_set.)
inline bool rounded_image(const RawNode &n) {
  namespace mode = sentryward::scalar_fold::instruction_mode;
  return mode::instruction(n.instruction) && (n.name == "Exp2" || !mode::approximate(n.name, n.instruction));
}

struct Importer;
// Defined in importer_reads.hpp.
inline std::optional<Id> raw_word_element(Importer &im, Id word);
inline std::optional<Id> raw_word64_element(Importer &im, Id word);
// Defined in order_preserving_max.hpp.
inline std::optional<Id> order_preserving_max_decode(Importer &im, Id x);

}  // namespace rg
