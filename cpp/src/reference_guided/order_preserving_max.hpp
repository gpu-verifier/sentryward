#pragma once
#include "importer.hpp"
#include <algorithm>
#include <functional>
#include <optional>
#include <unordered_map>

namespace rg {

// Rule (order-preserving float maximum): for f32 bits b let enc(b) = b xor ((b >>s 31) | 2^31) and
// dec(k) = k xor (k >=s 0 ? 2^32 - 1 : 2^31), its inverse. enc is strictly increasing from the IEEE
// order of the non-NaN encodings (-0 just below +0) to the unsigned order, so an unsigned maximum of
// encodings (atom.max.u32 / redux.sync.max.u32 on sign-flipped words) decodes to the maximum of the
// values: dec(max_u32(enc(floatbits(v_1)), ..., k)) read as f32 = max(v_1, ..., dec(k) read as f32).
//
// Form (as imported): xor(M, select(P, 2^32 - 1, 2^31)) with P the test M < 2^31 (extractbits(M, 31, 1)
// == 0, or the arms swapped for the test M >= 2^31), M a tree of max and select nodes whose leaves are
//   - xor(B, word_or_32(2^31, word_32(floor(S / 2^31)))), i.e. enc(B), with B the bits of an f32 value v
//     (floatbits_f32(v) of a register, or readbits_32 of an input element whose typed f32 read is v) and S the
//     signed reading of the same bits (signed_32(B), or the typed s32 read of the same element), taken as v;
//     v must be a finite value or an infinity (no NaN): a negative NaN would encode below -inf and lose the
//     unsigned maximum, which a float maximum does not do; anything else is refused;
//   - an integer constant k in [0, 2^32), taken as dec(k) by the exact binary32 constant decode (NaN and
//     -0 patterns stay refused there), e.g. the seed 8388608 = enc(-FLT_MAX).
// A select of encodings is the encoding of the select (enc is a bijection), so it decodes arm by arm.
// Each max level becomes Arena::maximum of the decoded operands after Importer::in_range (the range
// premise drops a -FLT_MAX operand beside a finite one, as at any float Maximum).
// Exactness: hardware rounding is non-decreasing, so max commutes with it and the ideal value of the
// largest encoding is the maximum of the ideal values; +0 and -0 are the same real.
// Cost: O(distinct nodes of the max tree), memoized per call; depth bounded.
// Tried after every other bitcast rule, just before the refusal.
inline auto order_preserving_max_decode(Importer &im, Id x) -> std::optional<Id> {
  Arena &a = im.arena;
  if (a.nodes[x].op != "xor" || a.nodes[x].args.size() != 2) return std::nullopt;
  const Z ones = pow2(32) - 1, top = pow2(31);
  const auto constant_is = [&](Id id, const Z &v) {
    const auto c = a.value(id);
    return c && *c == Q(v);
  };
  // Whether p tests m < 2^31 (true) or m >= 2^31 (false).
  const auto top_bit_test = [&](Id p, Id m) -> std::optional<bool> {
    const auto &c = a.nodes[p];
    if (c.op != "compare" || c.args.size() != 2 || !c.data.empty()) return std::nullopt;
    for (unsigned side = 0; side != 2; ++side) {
      const Id tested = c.args[side];
      const auto k = a.value(c.args[1 - side]);
      if (!k) continue;
      const auto &b = a.nodes[tested];
      if (b.op == "extractbits" && b.args.size() == 1 && b.args[0] == m && b.data.size() == 2 &&
          b.data[0] == Q(31) && b.data[1] == Q(1) && (*k == 0 || *k == 1)) {
        if (c.tag == "eq") return *k == 0;
        if (c.tag == "ne") return *k == 1;
      }
      if (tested == m) {
        const std::string op = side == 0 ? c.tag : Arena::reverse_comparison(c.tag);
        if ((op == "lt" && *k == Q(top)) || (op == "le" && *k == Q(top - 1))) return true;
        if ((op == "ge" && *k == Q(top)) || (op == "gt" && *k == Q(top - 1))) return false;
      }
    }
    return std::nullopt;
  };
  Id m = invalid;
  for (unsigned side = 0; side != 2 && m == invalid; ++side) {
    const auto &s = a.nodes[a.nodes[x].args[side]];
    if (s.op != "select" || s.args.size() != 3) continue;
    const Id word = a.nodes[x].args[1 - side];
    const auto clear = top_bit_test(s.args[0], word);
    if (!clear) continue;
    const Id when_clear = *clear ? s.args[1] : s.args[2], when_set = *clear ? s.args[2] : s.args[1];
    if (constant_is(when_clear, ones) && constant_is(when_set, top)) m = word;
  }
  if (m == invalid) return std::nullopt;

  // The f32 value whose bits are `bits` and the signed 32-bit readings of those bits the sign mask may use:
  // floatbits_f32(v) (bits of a floating register): v, signed(bits) (or signed of its 32-bit word);
  // readbits_32 of an input word (raw bits of a typed input element): the element's typed f32 read, and
  // signed(bits) or the typed s32 read of the same bytes (the importer's form of ld.s32 / shr.s32 of a
  // loaded word). Each typed read is the importer's own (Importer::typed_read), compared by node identity.
  const auto source_of = [&](Id bits) -> std::optional<std::pair<Id, std::vector<Id>>> {
    const auto &f = a.nodes[bits];
    std::vector<Id> signed_forms;
    if (f.op == "floatbits" && f.args.size() == 1 && f.tag == "f32" && f.data.size() == 1 && f.data[0] == Q(32))
      return std::pair(f.args[0], signed_forms);
    if (f.op == "readbits" && f.args.size() == 1 && f.data.size() == 1 && f.data[0] == Q(32)) {
      try {
        const std::string raw = f.tag;
        const Id address = f.args[0];
        const Id value = im.typed_read(raw, address, "f32");
        signed_forms.push_back(im.typed_read(raw, address, "s32"));
        return std::pair(value, signed_forms);
      } catch (const Unsupported &) {
        return std::nullopt;
      }
    }
    return std::nullopt;
  };
  // enc(bits) -> the f32 value of bits, for a value that is finite or an infinity.
  const auto encoded = [&](Id w) -> std::optional<Id> {
    const auto &n = a.nodes[w];
    if (n.op != "xor" || n.args.size() != 2) return std::nullopt;
    for (unsigned side = 0; side != 2; ++side) {
      const Id bits = n.args[side], mask = n.args[1 - side];
      const auto &o = a.nodes[mask];
      if (o.op != "word_or" || o.args.size() != 2 || o.data.size() != 1 || o.data[0] != Q(32)) continue;
      for (unsigned j = 0; j != 2; ++j) {
        if (!constant_is(o.args[j], top)) continue;
        const auto &wd = a.nodes[o.args[1 - j]];
        if (wd.op != "word" || wd.args.size() != 1 || wd.data.size() != 1 || wd.data[0] != Q(32)) continue;
        const auto &q = a.nodes[wd.args[0]];
        if (q.op != "idiv" || q.args.size() != 1 || q.data.size() != 1 || q.data[0] != Q(top)) continue;
        const Id sign_source = q.args[0];
        const auto source = source_of(bits);
        if (!source) continue;
        bool same = std::find(source->second.begin(), source->second.end(), sign_source) != source->second.end();
        if (const auto &s = a.nodes[sign_source];
            !same && s.op == "signed" && s.args.size() == 1 && s.data.size() == 1 && s.data[0] == Q(32)) {
          Id inner = s.args[0];
          if (const auto &t = a.nodes[inner];
              inner != bits && t.op == "word" && t.args.size() == 1 && t.data.size() == 1 && t.data[0] == Q(32))
            inner = t.args[0];
          same = inner == bits;
        }
        if (!same) continue;
        const Id v = source->first;
        if (!a.nodes[v].facts.finite_or_negative_infinity() && a.nodes[v].op != "infinity") return std::nullopt;
        return v;
      }
    }
    return std::nullopt;
  };

  constexpr unsigned depth_limit = 4096;
  std::unordered_map<Id, Id> memo;
  Id failed = invalid;
  std::function<std::optional<Id>(Id, unsigned)> decode = [&](Id w, unsigned depth) -> std::optional<Id> {
    if (auto it = memo.find(w); it != memo.end()) return it->second;
    const auto fail = [&]() -> std::optional<Id> {
      if (failed == invalid) failed = w;
      return std::nullopt;
    };
    if (depth > depth_limit) return fail();
    const auto &n = a.nodes[w];
    std::optional<Id> out;
    if (const auto c = a.value(w)) {
      if (c->denominator() != 1 || *c < 0 || *c > Q(ones)) return fail();
      const Z k = c->numerator();
      const Z bits = k < top ? ones - k : k - top;  // k xor (2^32 - 1), or k xor 2^31
      try {
        out = im.cast(a.constant(Q(bits)), "b32", "f32", true);
      } catch (const Unsupported &) {
        return fail();
      }
    } else if (n.op == "max" && !n.args.empty()) {
      const std::vector<Id> operands = n.args;
      std::vector<Id> values;
      values.reserve(operands.size());
      for (Id operand : operands) {
        const auto v = decode(operand, depth + 1);
        if (!v) return std::nullopt;
        values.push_back(*v);
      }
      out = a.maximum(im.in_range(std::move(values), "f32", true));
    } else if (n.op == "select" && n.args.size() == 3) {
      const Id p = n.args[0], t = n.args[1], f = n.args[2];
      const auto yes = decode(t, depth + 1);
      if (!yes) return std::nullopt;
      const auto no = decode(f, depth + 1);
      if (!no) return std::nullopt;
      out = a.select(p, *yes, *no);
    } else {
      out = encoded(w);
    }
    if (!out) return fail();
    memo.emplace(w, *out);
    return out;
  };
  if (auto value = decode(m, 0)) {
    ++a.stats["order_preserving_max_decodes"];
    a.stats["order_preserving_max_decode_nodes"] += memo.size();
    return value;
  }
  throw Unsupported("order-preserving maximum decode: operand form not supported", "expression_form_unsupported",
                    {{"bits", a.render(x, 5)}, {"operand", a.render(failed == invalid ? m : failed, 6)}});
}

} // namespace rg
