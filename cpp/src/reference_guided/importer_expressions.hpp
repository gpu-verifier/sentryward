#pragma once
#include "importer.hpp"
#include "log_ratio_rounding.hpp"

namespace rg {

// Rule (storage range, Max fold seed): a Max fold with count > 0 whose constant initial value is
// never above its element's storage lower end (Arena::storage_range, e.g. a -FLT_MAX seed over
// f16 inputs) equals the fold seeded with -inf, the reference's identity: max(c, max_i e_i) =
// max_i e_i when every e_i >= c. Exact under the ideal-real model. O(one storage_range query).
inline auto Importer::storage_dominated_initial(Id initial, Id element, const Q &count) -> Id {
  const auto c = arena.value(initial);
  if (!c || count <= 0) return initial;
  const auto lo = arena.storage_range(element).first;
  if (!lo || *lo < *c) return initial;
  ++arena.stats["storage_range_fold_seeds"];
  return arena.infinity(-1);
}

// At a Maximum (Minimum), an operand imported as the type's most negative (largest) finite value
// -MAX (MAX) never decides it in hardware when another operand's hardware value set lies at or above
// -MAX (at or below MAX); it is dropped, without the range premise of in_range. Records
// range_bounds_proved. O(operands) besides the memoized sets.
inline auto Importer::proved_in_range(std::vector<Id> x, const RawNode &n, bool maximum, const Env &env) -> std::vector<Id> {
  const auto format = float_format(n.type);
  if (!hardware_values || !format || x.size() != n.operands.size()) return x;
  const Q bound = maximum ? -largest_finite(*format) : largest_finite(*format);
  std::vector<uint8_t> at_bound(x.size());
  for (size_t j = 0; j < x.size(); ++j)
    if (const auto v = arena.value(x[j]); v && *v == bound) at_bound[j] = 1;
  if (std::none_of(at_bound.begin(), at_bound.end(), [](uint8_t b) { return b; })) return x;
  bool dominated = false;
  const Extended limit{0, bound};
  for (size_t j = 0; j < x.size() && !dominated; ++j) {
    if (at_bound[j]) continue;
    const auto s = edge_set(n.operands[j], &env, 0);
    dominated = !s.nan && (maximum ? !s.neg && (!s.real || !before(s.lo, limit))
                                   : !s.pos && (!s.real || !before(limit, s.hi)));
  }
  if (!dominated) return x;
  std::vector<Id> kept;
  for (size_t j = 0; j < x.size(); ++j)
    if (!at_bound[j]) kept.push_back(x[j]);
  arena.stats["range_bounds_proved"] += x.size() - kept.size();
  return kept;
}

// A comparison of a Select of two constants with a constant, decided arm by arm: the Select's
// Boolean condition, its complement 1 - p, or a constant. This is a predicate carried through an
// integer (selp 1, 0, then setp.ne 0) or any other constant pair. The Select may sit under
// shells that apply to each arm (Arena::selected_constants: a sum with constants, a scaling, a
// word, a max with constants, a clamp), e.g. word(select(q, 0, 111) - 1) <= 62. Exact.
// O(size of the shells, at most Arena::guard_region_depth_limit levels).
inline auto Importer::selected_comparison(const std::string &op, Id x, Id y) -> std::optional<Id> {
  if (!Arena::valid_comparison(op)) return {};
  for (unsigned side = 0; side != 2; ++side) {
    const Id chosen = side ? y : x;
    const auto other = arena.value(side ? x : y);
    if (!other) continue;
    const auto arms = arena.selected_constants(chosen);
    if (!arms) {
      // One constant arm, decided by the Select's own condition: [select(c, A, K) op v] for a Boolean
      // c, a constant K and a finite A is [A op v] where c holds and the constant truth d of [K op v]
      // elsewhere. When c implies [A op v] (Arena::boolean_implies) that is d ? 1 : c; when c implies
      // its negation, d ? not c : 0 (not x is [x == 0]). With K on the true arm it is c ? d : [A op v]:
      // d ? 1 : not c when not c implies [A op v], and d ? c : 0 when not c implies its negation.
      // Every other case keeps its Select. Inspects this one Select. Exact.
      const auto chosen_node = arena.nodes[chosen];
      if (chosen_node.op != "select" || chosen_node.args.size() != 3 || !arena.boolean_node(chosen_node.args[0])) continue;
      const auto yes_constant = arena.value(chosen_node.args[1]), no_constant = arena.value(chosen_node.args[2]);
      if (bool(yes_constant) == bool(no_constant)) continue;
      const bool constant_when_true = bool(yes_constant);
      const Q k = constant_when_true ? *yes_constant : *no_constant;
      const Id open = chosen_node.args[constant_when_true ? 2 : 1], condition = chosen_node.args[0];
      if (!arena.nodes[open].facts.finite) continue;
      const Q &l = side ? *other : k, &r = side ? k : *other;
      const bool decided = op == "eq" ? l == r : op == "ne" ? l != r : op == "lt" ? l < r :
                           op == "le" ? l <= r : op == "gt" ? l > r : l >= r;
      const Id partner = side ? x : y;
      const Id inner = side ? arena.compare(op, partner, open) : arena.compare(op, open, partner);
      const auto negate = [&](Id b) { return arena.compare("eq", b, arena.zero); };
      Id result = invalid;
      if (!constant_when_true) {
        if (inner == arena.one || arena.boolean_implies(condition, inner)) result = decided ? arena.one : condition;
        else if (inner == arena.zero || arena.boolean_implies(condition, negate(inner))) result = decided ? negate(condition) : arena.zero;
      } else {
        const Id not_condition = negate(condition);
        if (inner == arena.one || arena.boolean_implies(not_condition, inner)) result = decided ? arena.one : not_condition;
        else if (inner == arena.zero || arena.boolean_implies(not_condition, negate(inner))) result = decided ? condition : arena.zero;
      }
      if (result == invalid) continue;
      ++arena.stats["condition_decided_select_comparisons"];
      return result;
    }
    const auto &[condition, yes_value, no_value] = *arms;
    const std::optional<Q> yes = yes_value, no = no_value;
    const auto &bounds = arena.nodes[condition].bounds;
    if (!bounds || bounds->first < 0 || bounds->second > 1 ||
        !arena.known_bits(condition).integer) continue;
    if (arena.nodes[chosen].op != "select") ++arena.stats["constant_select_shell_comparisons"];
    const auto holds = [&](const Q &arm) {
      const Q &l = side ? *other : arm, &r = side ? arm : *other;
      return op == "eq" ? l == r : op == "ne" ? l != r : op == "lt" ? l < r :
             op == "le" ? l <= r : op == "gt" ? l > r : l >= r;
    };
    const bool when_true = holds(*yes), when_false = holds(*no);
    ++arena.stats["constant_select_comparisons"];
    if (when_true == when_false) return when_true ? arena.one : arena.zero;
    if (when_true) return condition;
    // The complement of a comparison of finite values is the complementary comparison.
    const auto p = arena.nodes[condition];
    if (p.op == "compare" && p.args.size() == 2 && p.data.empty() &&
        arena.nodes[p.args[0]].facts.finite && arena.nodes[p.args[1]].facts.finite)
      return arena.compare(Arena::complement_comparison(p.tag), p.args[0], p.args[1]);
    return arena.sub(arena.one, condition);
  }
  return {};
}

// select(p, select(p, a, b), c) = select(p, a, c) and select(p, a, select(p, b, c)) = select(p, a, c):
// an arm that is itself a Select on the same predicate takes the branch the outer Select fixes.
// The inner Select is already canonical (Arena::select turns ne/ge/gt into eq/lt/le with swapped
// arms), so p is compared both as itself and as that canonical complement (the arms then swap).
// Only this importer Select, not the Arena constructor. Exact. O(1).
inline auto Importer::same_condition_arms(Id p, Id yes, Id no) -> std::pair<Id, Id> {
  Id complement = invalid;
  const auto &c = arena.nodes[p];
  if (c.op == "compare" && c.args.size() == 2 && c.data.empty() &&
      (c.tag == "ne" || c.tag == "ge" || c.tag == "gt") &&
      arena.nodes[c.args[0]].facts.finite && arena.nodes[c.args[1]].facts.finite) {
    const auto args = c.args;
    complement = arena.compare(c.tag == "ne" ? "eq" : c.tag == "ge" ? "lt" : "le", args[0], args[1]);
  }
  // The branch of select(q, u, v) taken when p holds (taken) or fails (!taken), if q is p or its complement.
  const auto branch = [&](Id arm, bool taken) -> Id {
    const auto &inner = arena.nodes[arm];
    if (inner.op != "select" || inner.args.size() != 3) return arm;
    const Id q = inner.args[0];
    if (q == p) { ++arena.stats["same_condition_select_arms"]; return inner.args[taken ? 1 : 2]; }
    if (complement != invalid && q == complement) {
      ++arena.stats["same_condition_select_arms"]; return inner.args[taken ? 2 : 1];
    }
    return arm;
  };
  return {branch(yes, true), branch(no, false)};
}

// Bit b of an integer word v in [0, 2^w), exactly: a constant's bit; for a Select of two such words,
// the Select of their bits; for the w-bit complement 2^w - 1 - z of such a word z, one minus z's
// bit; for a sum of nonnegative integer terms whose possible one bits (known_bits) are pairwise
// disjoint, which is their OR, the bit of the one term (or constant) that may set it; otherwise
// the arena's bit slice. O(depth * terms) known-bits lookups.
inline auto Importer::bit_of(Id v, unsigned b, unsigned w, unsigned depth) -> Id {
  const auto in_word = [&](Id z) { return whole_word(z, w); };
  if (auto value = arena.value(v); value && value->denominator() == 1 && *value >= 0)
    return arena.constant(Q(modz(floorz(value->numerator(), pow2(b)), Z(2))));
  const auto n = arena.nodes[v];
  if (n.op == "select" && n.args.size() == 3 && depth < bit_of_depth_limit &&
      in_word(n.args[1]) && in_word(n.args[2])) {
    const Id yes = bit_of(n.args[1], b, w, depth + 1), no = bit_of(n.args[2], b, w, depth + 1);
    return arena.select(n.args[0], yes, no, true);
  }
  if (n.op != "add" || depth >= bit_of_depth_limit || n.args.size() > bit_of_sum_terms)
    return arena.bit_slice(v, b, 1);
  Q offset = 0;
  std::vector<std::pair<Id, Q>> parts;
  for (const auto &[t, c] : arena.terms(v)) {
    if (t == arena.one) offset += c;
    else parts.emplace_back(t, c);
  }
  const auto all = [&](auto predicate) {
    return std::all_of(parts.begin(), parts.end(), [&](const auto &p) { return predicate(p.second); });
  };
  if (offset == Q(pow2(w) - 1) && all([](const Q &c) { return c < 0; })) {
    std::vector<Id> negated;
    for (const auto &[t, c] : parts) negated.push_back(arena.mul({arena.constant(-c), t}));
    const Id z = arena.add(std::move(negated));
    if (in_word(z)) return arena.sub(arena.one, bit_of(z, b, w, depth + 1));
  }
  if (offset >= 0 && offset.denominator() == 1 &&
      all([](const Q &c) { return c > 0 && c.denominator() == 1; })) {
    const Z mask = pow2(w) - 1;
    Z taken = offset.numerator();
    Id owner = invalid;
    bool disjoint = taken <= mask;
    for (const auto &[t, c] : parts) {
      const Id term = c == 1 ? t : arena.mul({arena.constant(c), t});
      if (!in_word(term)) { disjoint = false; break; }
      const Z possible = mask ^ (arena.known_bits(term).zero & mask);
      if ((possible & taken) != 0) { disjoint = false; break; }
      taken |= possible;
      if (((possible >> b) & 1) != 0) owner = term;
    }
    if (disjoint) {
      if (((offset.numerator() >> b) & 1) != 0) return arena.one;
      return owner == invalid ? arena.zero : bit_of(owner, b, w, depth + 1);
    }
  }
  return arena.bit_slice(v, b, 1);
}

// x & y of an integer type whose operands are both non-constant: the sum over the bits b of
// 2^b * bit(x, b) * bit(y, b), exact for the two w-bit words. O(w) bit products.
inline auto Importer::bitwise_and(Id x, Id y, const std::string &t) -> std::optional<Id> {
  const unsigned w = width(t);
  if (w == 0 || w > bitwise_and_width_limit) return {};
  const Id lhs = word(x, w), rhs = word(y, w);
  std::vector<Id> terms;
  for (unsigned b = 0; b < w; ++b) {
    const Id l = bit_of(lhs, b, w);
    if (l == arena.zero) continue;
    const Id r = bit_of(rhs, b, w);
    if (r == arena.zero) continue;
    terms.push_back(arena.mul({arena.constant(Q(pow2(b))), l, r}));
  }
  ++arena.stats["bitwise_and_bit_products"];
  const Id result = arena.add(std::move(terms));
  return t.starts_with("s") ? cast(result, "u" + std::to_string(w), t) : result;
}

// A leaf node (Constant, Index, InputParameter, InitialCell, InputValue), or nothing for any other kind.
inline auto Importer::make_leaf(const RawNode &n, const std::vector<Id> &x, const Env &ctx) -> std::optional<Id> {
  const std::string &k = n.kind, &t = n.type, &name = n.name;
  if (k == "Constant")
    return literal(name, t);
  if (k == "Index") {
    Id index=ctx.at(n.level);
    packed_decoders.known_integers.insert(index);
    fp4_boundaries.known_integers.insert(index);
    return index;
  }
  if (k == "InputParameter") {
    if (side_inputs.contains("parameter_constants") &&
        side_inputs["parameter_constants"].contains(name)) {
      const auto &c = side_inputs["parameter_constants"][name];
      return literal(c["literal"], c["type"]);
    }
    const Id atom = arena.intern("atom", {}, {}, mapped_name(side_inputs, "parameters", name), {true, false, false});
    // Rule (shared symbolic parameter): a parameter field both sides read as a symbol
    // (shared_parameters) is one atom, the field's unsigned bits; a signed read s<w> of it (the reference's
    // int64 read, or a kernel's ld.param.s64) is that word's two's-complement value, signed_word(atom, w),
    // and an unsigned or bit read (b64, u64) is the atom. So every read on either side has its own exact
    // value of the same word, in every use (arithmetic, comparisons). Exact. O(1).
    if (shared_parameters.contains(name) && t.size() > 1 && t[0] == 's' && width(t) <= 64) {
      ++arena.stats["shared_parameter_signed_reads"];
      return typed_integer_fact(arena.signed_word(atom, width(t)), t);
    }
    return typed_integer_fact(atom, t);
  }
  if (k == "InitialCell" || k == "InputValue") {
    if (x.size() != 1)
      throw Unsupported("input read expects one byte-offset operand");
    if(t=="e8m0" || t=="ue8m0")return typed_e8m0_input(name,x[0]);
    if (t == "ue4m3")
      return typed_ue4m3_input(name, x[0]);
    // Rule (bool element): a bool tensor element (PyTorch torch.bool, C++ bool) is one
    // byte; its truth value is [byte != 0], the reading of a stored byte as a predicate (as the
    // kernel's ld.b8 + setp.ne does). No premise that the byte is 0 or 1 is added: a kernel using
    // the raw byte as a number differs from this reading on other bytes and stays unproved. Only
    // for an input laid out with one-byte elements. O(1).
    if (t == "pred") {
      if (!side_inputs.contains("layouts") || !side_inputs["layouts"].contains(name) ||
          side_inputs["layouts"][name].value("element_bytes", 0u) != 1u)
        throw Unsupported("predicate input read requires a one-byte bool layout: " + name);
      Id byte;
      if (auto fixed = fixed_bits(name, x[0], 8)) byte = *fixed;
      else if (auto element = contracted_word(name, x[0], 8)) byte = *element;
      else byte = arena.intern("readbits", x, {Q(8)}, name, {true, false, true}, std::pair(Q(0), Q(255)));
      ++arena.stats["bool_byte_reads"];
      return arena.compare("ne", byte, arena.zero);
    }
    // Rule (s8 element): a signed byte element is the two's-complement value of its
    // stored byte, b - 256 floor(b / 128) (twos_complement_value), built from the same raw byte node as a
    // u8 read (readbits(addr, 8), or the fixed/contracted byte), so a reference that receives the raw
    // bytes (the capture has no int8 type) and decodes them (`where(b >= 128, b - 256, b)`,
    // twos_complement_select, or `(b ^ 128) - 128`) meets the kernel's ld.s8. Exact (the element is that
    // byte). Only for an input laid out with one-byte elements; wider signed elements keep their typed
    // read (and its declared ranges). O(1).
    if (t == "s8" && side_inputs.contains("layouts") && side_inputs["layouts"].contains(name) &&
        side_inputs["layouts"][name].value("element_bytes", 0u) == 1u) {
      Id byte;
      if (auto fixed = fixed_bits(name, x[0], 8)) byte = *fixed;
      else if (auto element = contracted_word(name, x[0], 8)) byte = *element;
      else byte = arena.intern("readbits", x, {Q(8)}, name, {true, false, true}, std::pair(Q(0), Q(255)));
      ++arena.stats["signed_byte_reads"];
      return twos_complement_value(arena, byte, 8);
    }
    if ((t.starts_with("b") && !t.starts_with("bf")) || t.starts_with("u")) {
      if (auto fixed = fixed_bits(name, x[0], width(t))) return *fixed;
      if (auto element = contracted_word(name, x[0], width(t))) return *element;
      return arena.intern("readbits", x, {Q(width(t))}, name, {true, false, true},
                      std::pair(Q(0), Q(pow2(width(t)) - 1)));
    }
    const Id element = typed_read(name, x[0], t);
    if (t.starts_with("s") && width(t) >= 16 && width(t) <= 64 && arena.nodes[element].op == "read")
      signed_element_storage.emplace(element, SignedElementStorage{name, x[0], width(t)});
    return element;
  }
  return std::nullopt;
}

// A Fold node; body binds its binder.
inline auto Importer::make_fold(const RawNode &n, const std::vector<Id> &x, const Env &body) -> Id {
  const std::string &t = n.type;
  const auto &f = n;
  Id var = body.at(f.level);
  Q count = Q(f.count);
  const std::string &reducer = f.reducer;
  // Rule (binder-independent Max or Min fold): a Max (Min) fold of count >= 1 steps
  // whose body does not depend on the fold's binder takes the maximum (minimum) of its initial value and
  // the same value count times, which is max(initial, body) (min(initial, body)) by idempotence. Exact over
  // the integers and the extended reals, e.g. a causal row maximum seeded with -inf over a tile whose every
  // score is the mask's -inf: max(-inf, -inf) = -inf, so the row's [m == -inf] guard is decided. O(log)
  // (the body's free-binder set) plus one Maximum.
  if ((reducer == "Max" || reducer == "Min") && x.size() == 2 && count >= 1 && !arena.depends(x[1], var)) {
    ++arena.stats["closed_form_constant_body_extremum_folds"];
    if (reducer == "Max") return arena.maximum({x[0], x[1]});
    return arena.neg(arena.maximum({arena.neg(x[0]), arena.neg(x[1])}));
  }
  if (reducer == "Min") {
    // Ideal-real minimum shares the maximum normal form, as Minimum does:
    // min(s, b_0, ..., b_{n-1}) = -max(-s, -b_0, ..., -b_{n-1}) exactly,
    // for integers and extended reals (the +inf identity becomes -inf).
    Id initial = arena.neg(x.at(0)), element = arena.neg(x.at(1));
    if (floating(n.type)) initial = storage_dominated_initial(initial, element, count);
    return arena.neg(arena.intern("fold", {initial, element}, {Q(var), count}, "Max",
                          arena.fold_facts(initial, element, count, true, var)));
  }
  // The PTX side's artifact bypasses the document reader's reducer check;
  // every rule below interprets a non-Max fold as a sum.
  if (reducer != "Sum" && reducer != "Max")
    throw Unsupported("unsupported Fold reducer " + reducer);
  if (reducer == "Max" && x.size() == 2 && floating(n.type)) {
    const Id initial = storage_dominated_initial(x[0], x[1], count);
    if (initial != x[0])
      return arena.intern("fold", {initial, x[1]}, {Q(var), count}, reducer,
                      arena.fold_facts(initial,x[1],count,true,var));
  }
  // An integer Sum fold of at most 32 bits (the s32 accumulator of an integer warp MMA) is the
  // exact sum only while it stays inside its type: a wrapping or saturating accumulation differs
  // beyond it. Its range is initial + count x body (the body's bounds hold at every binder
  // value); the fold carries that range, and one outside the type (or unknown) is refused. O(1).
  if (reducer == "Sum" && (t.starts_with("s") || t.starts_with("u")) && !floating(t) && width(t) <= 32) {
    const unsigned w = width(t);
    const Q low = t.starts_with("s") ? -Q(pow2(w - 1)) : Q(0);
    const Q high = t.starts_with("s") ? Q(pow2(w - 1) - 1) : Q(pow2(w) - 1);
    const auto &si = arena.nodes[x[0]], &se = arena.nodes[x[1]];
    const bool bounded = si.facts.finite && se.facts.finite && si.bounds && se.bounds && count >= 0;
    const Q lo = bounded ? si.bounds->first + count * se.bounds->first : Q(0);
    const Q hi = bounded ? si.bounds->second + count * se.bounds->second : Q(0);
    if (!bounded || lo < low || hi > high)
      throw Unsupported("integer " + t + " Sum fold is not proved inside its type range (wrapping or saturation "
                        "is not modelled)", "integer_fold_range_not_proven", {{"type", t}});
    ++arena.stats["integer_sum_folds_in_range"];
    return arena.intern("fold", x, {Q(var), count}, reducer, arena.fold_facts(x[0], x[1], count, false, var),
                    std::pair(lo, hi));
  }
  // Rule (binder-independent Sum fold): a real Sum fold whose body does not depend on
  // the fold's binder adds the same value count times, so it is initial + count * body over the reals
  // (e.g. a loop-compressed sample counter `n += 1.f`, which Welford/Chan merges then use as a
  // constant weight). Exact for finite operands; integer folds keep the range rule above. O(log) (the
  // body's free-binder set) plus one add and one multiply.
  if (reducer == "Sum" && floating(t) && x.size() == 2 && count >= 0 && count.denominator() == 1 &&
      arena.nodes[x[0]].facts.finite && arena.nodes[x[1]].facts.finite && !arena.depends(x[1], var)) {
    ++arena.stats["closed_form_constant_body_sum_folds"];
    return arena.add({x[0], arena.mul({arena.constant(count), x[1]})});
  }
  // Rule (range of a real Sum fold): a Sum fold of a finite initial value in [l0, h0] and a
  // finite body whose bounds [l, h] hold at every binder value (they are the body's own interval) lies in
  // [l0 + count l, h0 + count h], e.g. a reference matmul of integer-valued operands; the fold carries
  // that interval (what integral conversions read). Exact interval arithmetic. O(1).
  if (reducer == "Sum" && x.size() == 2 && count >= 0 && count.denominator() == 1) {
    const auto &si = arena.nodes[x[0]], &se = arena.nodes[x[1]];
    if (si.facts.finite && se.facts.finite && si.bounds && se.bounds) {
      const auto range = std::pair(si.bounds->first + count * se.bounds->first,
                                   si.bounds->second + count * se.bounds->second);
      ++arena.stats["bounded_real_sum_folds"];
      return arena.intern("fold", x, {Q(var), count}, reducer, arena.fold_facts(x[0], x[1], count, false, var), range);
    }
  }
  return arena.intern("fold", x, {Q(var), count}, reducer,
                  arena.fold_facts(x[0],x[1],count,reducer=="Max",var));
}

// An integer, bitwise or division Operation (with the floating Absolute and FloorDivide rules among them), or
// nothing when none of these rules takes it.
inline auto Importer::make_integer_operation(const RawNode &n, const std::vector<Id> &x, const Env &ctx,
        const Env &body) -> std::optional<Id> {
  const std::string &t = n.type, &attr = n.attributes, &name = n.name;
  bool integer = !floating(t) && t != "pred";
  if(name=="BitNot") {
    if(!attr.empty() || x.size()!=1)throw Unsupported("BitNot attributes/arity; type="+t);
    if(t=="pred") {
      const auto bounds=arena.nodes[x[0]].bounds;
      if(!bounds || bounds->first<0 || bounds->second>1)
        throw Unsupported("predicate NOT operand outside Boolean range");
      return arena.sub(arena.one,x[0]);
    }
    if(!integer || t.empty() || (t[0]!='s' && t[0]!='u' && t[0]!='b'))
      throw Unsupported("BitNot requires integer/bit type; type="+t);
    const unsigned w=width(t);
    const auto result=arena.sub(arena.constant(Q(pow2(w)-1)),word(x[0],w));
    return t.starts_with("s")?cast(result,"u"+std::to_string(w),t):result;
  }
  if (integer && (name == "Add" || name == "Subtract" || name == "Multiply" ||
                  name == "PtxMultiplyAdd" || name == "ShiftLeft")) {
    unsigned w = width(t);
    std::vector<Id> xx;
    for (Id z : x)
      xx.push_back(unwrap(z, w));
    Id y;
    if (name == "Add") {
      auto r = reconstruct(xx);
      y = r ? *r : arena.add(xx);
    } else if (name == "Subtract")
      y = arena.sub(xx.at(0), xx.at(1));
    else if (name == "Multiply" && attr.find("multiply=high") != attr.npos) {
      // mul.hi: the high w bits of the exact 2w-bit product of the w-bit operands, floor(x y / 2^w)
      // of their unsigned (for a signed type, signed) values (PTX ISA, mul). The low product
      // (a.mul below) would be a different value. Exact. O(1).
      if (x.size() != 2) throw Unsupported("high multiply arity");
      std::vector<Id> ops;
      for (Id z : x) {
        const Id v = word(z, w);
        ops.push_back(t.starts_with("s") ? arena.signed_word(v, w) : v);
      }
      y = arena.idiv(arena.mul(ops), pow2(w));
      ++arena.stats["integer_high_multiplies"];
    } else if (name == "Multiply" && attr.find("multiply=") != attr.npos && attr.find("multiply=wide") == attr.npos)
      throw Unsupported("integer multiply mode " + attr);
    else if (name == "Multiply")
      y = arena.mul(xx);
    else if (name == "PtxMultiplyAdd") {
      // mad.lo, and mad.wide: the full product of the 32-bit sources plus the wide addend,
      // read exactly as mul.wide's product is (multiply=wide above).
      if (attr.find(".lo.") == attr.npos && attr.find(".wide.") == attr.npos)
        throw Unsupported("multiply-add mode " + attr);
      if (attr.find(".wide.") != attr.npos) ++arena.stats["wide_multiply_adds"];
      y = arena.add({arena.mul({xx.at(0), xx.at(1)}), xx.at(2)});
    } else if (auto s = arena.value(xx.at(1)); s && s->denominator() == 1 && *s >= 0 && *s < Q(w)) {
      y = arena.mul({xx[0],
                 arena.constant(Q(pow2(s->numerator().convert_to<unsigned>())))});
    } else {
      // PTX shl: the count is the unsigned value of its (u32) operand; a count >= w gives 0
      // (clamped, not taken modulo w). A symbolic count is Arena::word_shl.
      if (n.operands.size() != 2) throw Unsupported("left shift arity");
      const auto &edge = n.operands[1];
      const std::string count_type = edge.converted_type.empty() ? raw_nodes.at(edge.node).type : edge.converted_type;
      if (floating(count_type)) throw Unsupported("left shift count type " + count_type);
      y = arena.word_shl(word(x.at(0), w), word(x.at(1), width(count_type)), w);
    }
    if (t.starts_with("s")) return arena.signed_word(y, w);
    return word(y, w);
  }
  if (name == "PtxBytePermute" && t == "b32" &&
      attr == "source=b32.b32 source_type=b32") {
    auto control = arena.value(x.at(2));
    if (!control || control->denominator() != 1 || *control < 0 || *control > 65535) {
      if (auto permuted = symbolic_byte_permute(word(x.at(0),32), word(x.at(1),32), word(x.at(2),32)))
        return *permuted;
      throw Unsupported("byte permute needs constant 16-bit selector");
    }
    return byte_permute(word(x.at(0),32), word(x.at(1),32), control->numerator().convert_to<unsigned>());
  }
  if (name == "PtxLogic3" && t == "b32" &&
      attr == "source=b32.b32 source_type=b32") {
    auto b = arena.value(x.at(1)), c = arena.value(x.at(2)), lut = arena.value(x.at(3));
    if (!b || !c || !lut || b->denominator()!=1 || c->denominator()!=1 ||
        lut->denominator()!=1 || *b<0 || *c<0 || *b>=Q(pow2(32)) || *c>=Q(pow2(32)) || *lut<0 || *lut>255)
      throw Unsupported("logic3 requires two constant masks and 8-bit LUT");
    return logic3_constants(word(x.at(0),32), b->numerator().convert_to<uint32_t>(),
                            c->numerator().convert_to<uint32_t>(), lut->numerator().convert_to<unsigned>());
  }
  if (name == "PtxBitExtract") {
    // PTX bfe.{u32,u64,s32,s64} d, a, pos, len with constant pos and len.
    // ISA: pos = b & 0xff, len = c & 0xff; d[i] = a[pos+i] for i < len and
    // pos+i <= msb, else sbit; sbit = 0 for unsigned or len == 0, else
    // a[min(pos+len-1, msb)]. So d is the field of width min(len, msb+1-pos)
    // at pos, sign-extended from its top bit for signed types; past msb the
    // field is empty and a signed d replicates a[msb].
    const unsigned w = width(t);
    if (!integer || (w != 32 && w != 64) || x.size() != 3 || t[0] == 'b')
      throw Unsupported("bit extract type/arity; type=" + t);
    auto pos_value = arena.value(x[1]), len_value = arena.value(x[2]);
    if (!pos_value || !len_value || pos_value->denominator() != 1 || len_value->denominator() != 1 ||
        *pos_value < 0 || *len_value < 0 || *pos_value >= Q(pow2(32)) || *len_value >= Q(pow2(32)))
      throw Unsupported("bit extract requires constant position and length");
    const unsigned pos = static_cast<unsigned>(pos_value->numerator().convert_to<uint64_t>() & 0xff);
    const unsigned len = static_cast<unsigned>(len_value->numerator().convert_to<uint64_t>() & 0xff);
    const bool sign = t[0] == 's';
    ++arena.stats["constant_bit_extracts"];
    if (len == 0) return arena.zero;
    const Id storage = word(x[0], w);
    if (pos >= w) return sign ? arena.signed_word(arena.bit_slice(storage, w - 1, 1), 1) : arena.zero;
    const unsigned field = std::min(len, w - pos);
    const Id bits = arena.bit_slice(storage, pos, field);
    return sign ? arena.signed_word(bits, field) : bits;
  }
  if (name == "ExtractBits") {
    auto off = arena.value(x.at(1));
    std::smatch m;
    static const std::regex re("width=(\\d+)");
    if (!std::regex_search(attr, m, re))
      throw Unsupported("extract bits metadata");
    unsigned w = std::stoul(m[1]);
    if (w == 0 || w > 256) throw Unsupported("extract bits width");
    if (!off) {
      auto bounds = arena.nodes[x.at(1)].bounds;
      if(n.operands.size()!=2)throw Unsupported("dynamic extract bits requires source type");
      const auto &source_edge=n.operands[0], &offset_edge=n.operands[1];
      std::string source_type=source_edge.converted_type.empty()?raw_nodes.at(source_edge.node).type:source_edge.converted_type;
      std::string offset_type=offset_edge.converted_type.empty()?raw_nodes.at(offset_edge.node).type:offset_edge.converted_type;
      unsigned source_width=width(source_type),result_width=width(t);
      if(floating(offset_type) || !bounds || bounds->first<0 || bounds->second+Q(w)>Q(source_width) ||
         result_width<w || (floating(t) && result_width!=w))
        throw Unsupported("dynamic extract bits requires in-range typed coordinate","expression_form_unsupported",
            J{{"source_type",source_type},{"offset_type",offset_type},{"result_type",t},{"slice_width",w},
              {"offset_lower",bounds?str(bounds->first):"unknown"},{"offset_upper",bounds?str(bounds->second):"unknown"}});
      Id storage=x[0];
      if(floating(source_type))storage=cast(storage,source_type,"b"+std::to_string(source_width),true);
      storage=word(storage,source_width);
      Id bits=arena.bit_slice(arena.word_shr(storage,x[1],source_width,false),0,w);
      ++arena.stats["parameterized_bit_extracts"];
      if(storage==arena.zero)++arena.stats["zero_dynamic_bit_extracts"];
      return floating(t)||t.starts_with("s")?
          cast(bits,(floating(t)?"b":"u")+std::to_string(result_width),t,true):bits;
    }
    if (off->denominator() != 1 || *off < 0 || *off>Q(UINT_MAX-w))
      throw Unsupported("extract bits offset");
    const auto result_width=width(t);
    if(result_width<w || (floating(t) && result_width!=w))
      throw Unsupported("extract bits result type width mismatch");
    // Projection's typed ExtractBits includes the interpretation of the
    // selected storage field. In particular bf16 is not the unsigned value
    // of its encoding. Reuse the same exact slice/cast path as type edges.
    unsigned source_width=256;
    auto storage=x[0];
    if(!n.operands.empty()) {
      const auto& e=n.operands[0];
      const auto source_type=e.converted_type.empty()?raw_nodes.at(e.node).type:e.converted_type;
      source_width=width(source_type);
      if(floating(source_type))storage=cast(storage,source_type,"b"+std::to_string(source_width),true);
    }
    if(floating(t) || t.starts_with("s")) {
      if(*off+Q(w)>Q(source_width))throw Unsupported("typed extract exceeds source width");
      const auto masked=arena.nodes[storage];
      if(floating(t) && (t=="f16" || t=="bf16" || t=="f32" || t=="f64") &&
         masked.op=="constant_bit_mask" && masked.args.size()==1 && masked.data.size()==2 &&
         *off+Q(w)<=masked.data[1]) {
        const auto shift=off->numerator().convert_to<unsigned>();
        Z lane=(masked.data[0].numerator()>>shift)&(pow2(w)-1);
        if(lane==pow2(w-1)-1) {
          auto selected=arena.intern("extractbits",{masked.args[0]},{*off,Q(w)},"",
              {true,false,true},std::pair(Q(0),Q(pow2(w)-1)));
          if(auto value=initial_typed_bits(selected,t)) {
            ++arena.stats["typed_input_sign_mask_abs"];
            return arena.absolute(*value);
          }
        }
      }
      auto bits=word(arena.idiv(storage,pow2(off->numerator().convert_to<unsigned>())),w);
      return cast(bits,(floating(t)?"b":"u")+std::to_string(result_width),t,true);
    }
    // The low w bits of an integer already in [0, 2^w) are the integer itself.
    if(*off==0 && whole_word(storage,w))return storage;
    // The low w bits are the truncation of the sum, so raw input words in it may be their typed
    // elements (congruent_typed_words; the slice below truncates).
    if(*off==0)storage=congruent_typed_words(*this,storage,w);
    return arena.bit_slice(storage,off->numerator().convert_to<unsigned>(),w);
  }
  if (name == "ShiftRight") {
    unsigned w = width(t);
    if(!integer || x.size()!=2)throw Unsupported("right shift operand type");
    Id source=word(x[0],w),shift=word(x[1],32);
    bool sign=t.starts_with("s");
    if(sign)source=cast(source,"u"+std::to_string(w),t);
    return arena.word_shr(source,shift,w,sign);
  }
  if (name == "BitOr" && integer && x.size() == 2) {
    const unsigned w=width(t);
    Id lhs=word(x[0],w), rhs=word(x[1],w);
    const auto finish=[&](Id value) {return t.starts_with("s")?
        cast(value,"u"+std::to_string(w),t):value;};
    return finish(arena.word_or(lhs,rhs,w));
  }
  if (name == "BitXor" && integer) {
    unsigned w = width(t);
    Id result = arena.bitxor(word(x.at(0), w), word(x.at(1), w));
    return t.starts_with("s") ? cast(result, "u" + std::to_string(w), t)
                              : result;
  }
  if (name == "Absolute") {
    if (!floating(t)) {
      // Rule (integer absolute value): PTX abs.sW is |x| except at x = -2^(W-1), whose result is
      // -2^(W-1) again (two's complement). For an integer operand whose bounds exclude that one
      // value, inside the signed range, the result is the ideal |x|. Any other operand (unbounded,
      // or reaching -2^(W-1)) is refused. Exact. O(1).
      const unsigned w = width(t);
      const auto &operand = arena.nodes[x.at(0)];
      if (t.starts_with("s") && x.size() == 1 && w >= 2 && w <= 64 && operand.facts.finite && operand.bounds &&
          operand.bounds->first > -Q(pow2(w - 1)) && operand.bounds->second < Q(pow2(w - 1)) &&
          arena.known_bits(x[0]).integer) {
        ++arena.stats["bounded_integer_absolutes"];
        return arena.absolute(x[0]);
      }
      throw Unsupported("integer Absolute adapter");
    }
    return arena.absolute(x.at(0));
  }
  if ((name == "BitAnd" || name == "BitOr" || name == "BitXor") && t == "pred") {
    const std::string logic=name=="BitAnd"?"AND":name=="BitOr"?"OR":"XOR";
    if(x.size()!=2) throw Unsupported("predicate "+logic+" arity");
    for(Id v:x) if(!arena.nodes[v].bounds || arena.nodes[v].bounds->first<0 || arena.nodes[v].bounds->second>1)
      throw Unsupported("predicate "+logic+" operand outside Boolean range");
    // On {0,1}: x&y = xy, x|y = 1-(1-x)(1-y) (De Morgan over NOT = 1-x), x^y = (x|y)(1-xy).
    // Each form is exact and keeps the result's bounds within [0,1].
    const Id both=arena.mul(x);
    if(name=="BitAnd")return both;
    const Id either=arena.sub(arena.one,arena.mul({arena.sub(arena.one,x[0]),arena.sub(arena.one,x[1])}));
    return name=="BitOr"?either:arena.mul({either,arena.sub(arena.one,both)});
  }
  if (name == "BitAnd") {
    auto m = arena.value(x.at(1));
    if ((!m || m->denominator() != 1) && integer)
      if (auto both = bitwise_and(x.at(0), x.at(1), t)) return *both;
    if (!m || m->denominator() != 1)
      throw Unsupported("nonconstant mask");
    Z mask = m->numerator();
    if (mask == 0)
      return arena.zero;
    // Rule (negative mask): on a signed w-bit integer a negative constant mask M
    // (-2^(w-1) <= M < 0) is the bit pattern M + 2^w; its top bit is the sign bit. In two's
    // complement x & M = (x & L) - 2^(w-1) * b, with L = M + 2^(w-1) (the pattern's bits below
    // w-1, a nonnegative mask the rules below take) and b = floor(x / 2^(w-1)) mod 2 (bit w-1 of x,
    // floor division gives the two's-complement bits of any integer); the sum lies in the signed
    // range. E.g. `bitmask & (1 << 31) - (1 << 32)` on int32. Exact. O(1) plus the mask L import.
    if (mask < 0) {
      if (!integer || !t.starts_with("s") || width(t) > 64 || mask < -Z(pow2(width(t) - 1)))
        throw Unsupported("negative mask");
      const unsigned w = width(t);
      const Z low_mask = mask + pow2(w - 1);
      const Id low = low_mask == 0 ? arena.zero : make(n, {x[0], arena.constant(Q(low_mask))}, ctx, body);
      const Id sign = arena.imod(arena.idiv(unwrap(x[0], w), pow2(w - 1)), 2);
      ++arena.stats["negative_constant_masks"];
      return arena.sub(low, arena.mul({arena.constant(Q(pow2(w - 1))), sign}));
    }
    // A constant mask of a Select of two integer constants is the Select of the two masked
    // constants (each alternative is one whole word). Exact. O(1).
    if (integer && mask < pow2(width(t))) {
      const unsigned w = width(t);
      const auto &chosen = arena.nodes[unwrap(x[0], w)];
      if (chosen.op == "select" && chosen.args.size() == 3) {
        const auto yes = arena.value(chosen.args[1]), no = arena.value(chosen.args[2]);
        if (yes && no && yes->denominator() == 1 && no->denominator() == 1) {
          const Id condition = chosen.args[0];
          const Z masked_yes = modz(yes->numerator(), pow2(w)) & mask, masked_no = modz(no->numerator(), pow2(w)) & mask;
          ++arena.stats["masked_constant_selects"];
          const Id selected = arena.select(condition, arena.constant(Q(masked_yes)), arena.constant(Q(masked_no)), true);
          return t.starts_with("s") ? arena.signed_word(selected, w) : selected;
        }
      }
    }
    // A word built from symbolic left shifts: each mask bit is decided by Arena::shifted_word_bit.
    if (integer && mask < pow2(width(t)))
      if (auto masked = arena.shifted_word_mask(x[0], mask))
        return t.starts_with("s") ? arena.signed_word(*masked, width(t)) : *masked;
    Z low = mask & -mask, span = mask / low + 1;
    if((arena.nodes[x[0]].op=="word_shr" || arena.nodes[x[0]].op=="word_or") && mask<pow2(width(t))) {
      std::vector<Id> bits;
      for(unsigned b=0;b<width(t);++b)if((mask&pow2(b))!=0)
        bits.push_back(arena.mul({arena.constant(Q(pow2(b))),arena.bit_slice(x[0],b,1)}));
      return arena.add(bits);
    }
    if ((span & (span - 1)) != 0) {
      if(!integer || mask>=pow2(width(t)))throw Unsupported("mask exceeds integer width");
      const Id storage=word(x[0],width(t));
      // A constant word under a constant mask is the constant (word & mask), the node's own value.
      if(auto v=arena.value(storage);v && v->denominator()==1 && *v>=0) {
        ++arena.stats["constant_bit_mask_folds"];
        return arena.constant(Q(Z(v->numerator() & mask)));
      }
      return arena.intern("constant_bit_mask",{storage},{Q(mask),Q(width(t))},"",
          {true,false,true},std::pair(Q(0),Q(mask)));
    }
    // Rule (raw words under a contiguous mask): the field low * ((X / low) mod span) depends only on X
    // modulo low * span, a power of two dividing 2^w (w <= 32), so a raw 32-bit input word in X may be
    // its typed element (congruent_typed_words: equal modulo 2^32). Exact. O(terms * rank).
    Id field_source = unwrap(x[0], width(t));
    if (integer && width(t) <= 32 && low * span <= pow2(width(t)))
      field_source = congruent_typed_words(*this, field_source, width(t));
    // Rule (bit field of a signed element): for X = floor(R / 2^a) (a >= 0) with R a typed
    // signed element read of width W (signed_element_storage) and 2^a * low * span <= 2^W, the field
    // depends only on R modulo 2^W, and R is congruent to its stored word S (the raw bits, readbits of
    // the same input at the same byte offset) modulo 2^W: floor(R / 2^a) = floor(S / 2^a) - 2^(W-a) q for an
    // integer q, and 2^(W-a) is a multiple of low * span. So the field is taken from S, a nonnegative word
    // whose bit slice is the field (Arena::bit_slice, the form the packed-decoder pass maps to canonical
    // storage bits: a reference that unpacks int4 nibbles from an int32 tensor, `(B >> 4p) & 15`, meets a
    // kernel that reads the bytes). Only for fields of at most 4 bits (span <= 16), the packed-decoder pass's
    // domain: wider fields of 32-bit words keep the typed element, the form congruent_typed_words gives a
    // kernel's raw words. Exact. O(1).
    {
      Id element = field_source; Z shift = 1;
      if (arena.nodes[element].op == "idiv" && arena.nodes[element].args.size() == 1 && arena.nodes[element].data.size() == 1 &&
          arena.nodes[element].data[0].denominator() == 1 && arena.nodes[element].data[0] > 0) {
        const Z d = arena.nodes[element].data[0].numerator();
        if ((d & (d - 1)) == 0) { shift = d; element = arena.nodes[element].args[0]; }
      }
      if (const auto it = signed_element_storage.find(element);
          it != signed_element_storage.end() && span <= 16 && shift * low * span <= pow2(it->second.width)) {
        const auto &storage = it->second;
        Id word;
        if (auto fixed = fixed_bits(storage.raw, storage.offset, storage.width)) word = *fixed;
        else if (auto contracted = contracted_word(storage.raw, storage.offset, storage.width)) word = *contracted;
        else word = arena.intern("readbits", {storage.offset}, {Q(storage.width)}, storage.raw, {true, false, true},
                             std::pair(Q(0), Q(pow2(storage.width) - 1)));
        ++arena.stats["signed_element_storage_fields"];
        // The field is the bit slice [log2(2^a low), + log2(span)) of the stored word (span and low are
        // powers of two here), the canonical form of a storage bit field.
        const unsigned lo = boost::multiprecision::msb(Z(shift * low)), count = boost::multiprecision::msb(span);
        return arena.mul({arena.constant(Q(low)), arena.bit_slice(word, lo, count)});
      }
    }
    return arena.mul({arena.constant(Q(low)),
                  arena.imod(arena.idiv(field_source, low), span)});
  }
  // Rule (floating floor division): aten.floor_divide of two floating values is
  // floor(a / b) of the real quotient (PyTorch div_floor; under ideal_real its fmod correction is exact and
  // gives the floor of the exact quotient). Built as the reference's own Divide and Floor (Arena::divide,
  // round_integral 'm'), so its definedness is the quotient's: a divisor not proved nonzero stays undefined.
  // E.g. ceil(r) spelled -floor_divide(-r, 1.0). Exact. O(1).
  if (name == "FloorDivide" && floating(t) && x.size() == 2) {
    if (!ideal) throw Unsupported("floating FloorDivide requires ideal_real");
    ++arena.stats["floating_floor_divisions"];
    return round_integral(arena.divide(x[0], x[1]), 'm');
  }
  // Rule (integer division by a symbolic positive divisor): a divisor y that is not a constant
  // but is a finite integer proved >= 1 (Arena::proved_positive_integer: by its bounds, or its positive fact, e.g.
  // max(v, 1) or a declared input range) gives the floor quotient
  // q = floor(x / y) (Arena::floor_quotient) and the floor remainder x - y q. FloorDivide and Modulo are floor
  // division (aten.floor_divide, aten.remainder); Divide and Remainder of integers truncate toward zero
  // (PTX div/rem, aten.div rounding_mode trunc, fmod), which is floor division only for a dividend proved >= 0,
  // so those require that proof as well (also for unsigned types). A divisor not proved >= 1 or a dividend not
  // proved >= 0 for a truncating division is refused. Exact. O(1).
  const auto symbolic_division = [&](bool truncating) -> Id {
    const auto &dividend = arena.nodes[x.at(0)];
    if (truncating && !dividend.facts.nn && !(dividend.bounds && dividend.bounds->first >= 0))
      throw Unsupported("truncating division by a symbolic divisor requires a dividend proved nonnegative");
    const Id q = arena.floor_quotient(x.at(0), x.at(1));
    if (name == "FloorDivide" || name == "Divide") return q;
    return arena.sub(x.at(0), arena.mul({x.at(1), q}));
  };
  if ((name == "FloorDivide" || name == "Modulo") && integer) {
    auto divisor = arena.value(x.at(1));
    if (!divisor) {
      if (!arena.proved_positive_integer(x.at(1)))
        throw Unsupported("FloorDivide requires positive constant integer divisor");
      return symbolic_division(false);
    }
    if (divisor->denominator() != 1 || *divisor <= 0)
      throw Unsupported("FloorDivide requires positive constant integer divisor");
    return name == "FloorDivide" ? integer_index_quotient(x.at(0), divisor->numerator())
                                 : arena.imod(x.at(0), divisor->numerator());
  }
  if (integer && (name == "Divide" || name == "Remainder")) {
    auto d = arena.value(x.at(1));
    if (!d) {
      if (!arena.proved_positive_integer(x.at(1)))
        throw Unsupported("dynamic index divisor");
      return symbolic_division(true);
    }
    if (d->denominator() != 1 || *d <= 0)
      throw Unsupported("dynamic index divisor");
    auto b = arena.nodes[x[0]].bounds;
    if (t.starts_with("s") && (!b || b->first < 0))
      throw Unsupported("signed truncation not floor");
    return name == "Divide" ? integer_index_quotient(x[0], d->numerator())
                            : arena.imod(x[0], d->numerator());
  }
  return std::nullopt;
}

// Any other Operation: floating arithmetic, selects, comparisons and transcendental functions.
inline auto Importer::make_floating_operation(const RawNode &n, const std::vector<Id> &x, const Env &ctx) -> Id {
  const std::string &t = n.type, &attr = n.attributes;
  std::string name = n.name;
  if (name == "Add")
    return arena.add(x);
  if (name == "Subtract")
    return arena.sub(x.at(0), x.at(1));
  if (name == "Multiply") {
    if (auto lse = compiler_lse(n, ctx)) return *lse;
    return arena.mul(x);
  }
  if (name == "Fma")
    return split_constant_low_part(n) ? x.at(2) : arena.add({arena.mul({x.at(0), x.at(1)}), x.at(2)});
  if (name == "Negate")
    return arena.neg(x.at(0));
  if (name == "Exp")
    return arena.neginf(x.at(0)) ? arena.zero : arena.exp(x[0]);
  // The rounded log2(e) literal is 1/ln 2 (ideal_rounded_operands), so the compiler's exp lowering
  // exp2(x * log2(e)) is exp(x) by the exact base change of Arena::exponential.
  if (name == "Exp2")
    return arena.neginf(x.at(0)) ? arena.zero : arena.exp2(x[0]);
  if (name == "Reciprocal")
    return arena.recip(x.at(0));
  if (name == "Divide")
    return arena.divide(x.at(0), x.at(1));
  if (name == "Select") {
    const auto [yes, no] = same_condition_arms(x.at(0), x.at(1), x.at(2));
    if (auto decoded = twos_complement_select(arena, x.at(0), yes, no)) return *decoded;
    return arena.select(x.at(0), yes, no, !floating(n.type));
  }
  if (name == "Maximum")
    return arena.maximum(in_range(proved_in_range(x, n, true, ctx), n.type, true));
  if (name == "Minimum") {
    // Ideal-real minimum shares the maximum normal form.
    std::vector<Id> negatives;
    for (Id operand : in_range(proved_in_range(x, n, false, ctx), n.type, false))
      negatives.push_back(arena.neg(operand));
    return arena.neg(arena.maximum(std::move(negatives)));
  }
  if (name == "Compare") {
    std::smatch m;
    static const std::regex re("predicate=(\\w+)");
    if (!std::regex_search(attr, m, re))
      throw Unsupported("missing predicate metadata");
    // Rule (ordered test): setp.num / setp.nan of two values that are not NaN in the ideal-real
    // model (finite reals or infinities) are true / false. Anything that may be NaN or undefined
    // keeps the refusal. O(1).
    if (m[1] == "ordered" || m[1] == "unordered") {
      const auto not_nan = [&](Id v) { return arena.nodes[v].facts.finite || arena.nodes[v].op == "infinity"; };
      if (x.size() != 2 || !not_nan(x[0]) || !not_nan(x[1]))
        throw Unsupported("comparison " + std::string(m[1]) + " of a value that may be NaN");
      ++arena.stats["ordered_comparisons_decided"];
      return m[1] == "ordered" ? arena.one : arena.zero;
    }
    if (auto decided = selected_comparison(m[1], x.at(0), x.at(1))) return *decided;
    return arena.compare(m[1], x.at(0), x.at(1));
  }
  static const std::map<std::string, std::string> cmp{
      {"Less", "lt"},         {"LessEqual", "le"}, {"Greater", "gt"},
      {"GreaterEqual", "ge"}, {"Equal", "eq"},     {"NotEqual", "ne"}};
  if (cmp.contains(name)) {
    if (auto decided = selected_comparison(cmp.at(name), x.at(0), x.at(1))) return *decided;
    return arena.compare(cmp.at(name), x.at(0), x.at(1));
  }
  if (name == "Log" || name == "Power") {
    if (!ideal || !floating(t))
      throw Unsupported("real Log/Power requires ideal_real floating expression");
    return name == "Log" ? arena.logarithm(x.at(0)) : arena.power(x.at(0), x.at(1));
  }
  if (name == "PtxLog2") {
    if (!ideal || !floating(t)) throw Unsupported("PtxLog2 requires ideal_real floating expression");
    return arena.logarithm(x.at(0), true);
  }
  if (name == "PtxSqrt") {
    if (!ideal) throw Unsupported("PtxSqrt requires ideal_real");
    name = "Sqrt";
  }
  if (name == "Rsqrt" || name == "PtxReciprocalSqrt")
    name = "ReciprocalSqrt";
  if (name == "PtxSin")
    name = "Sin";
  if (name == "PtxCos")
    name = "Cos";
  // tanh.approx.f32 (the only PTX tanh) is the exact hyperbolic tangent under ideal_real, as the
  // sin/cos/ex2/lg2 .approx forms above are their exact functions: equal only to Tanh on the other side.
  if (name == "PtxTanh")
    name = "Tanh";
  // The exact hyperbolic tangent in its logistic form (ideal_tanh), the one form of every tanh.
  if (name == "Tanh" && x.size() == 1 && floating(t)) return ideal_tanh(arena, x[0]);
  // Reference erf and ceil (aten.erf, aten.ceil): exact functions of the real argument, kept as
  // their own nodes. They equal only the same function on the other side; a software
  // approximation (e.g. a kernel's erff polynomial) is not identified with them.
  if (name == "Ceil" && x.size() == 1 && floating(t)) {
    if (const auto v = arena.value(x[0])) return arena.constant(Q(-floorz(-v->numerator(), v->denominator())));
    if (const auto k = log_ratio_ceil(arena, x[0])) return arena.constant(Q(*k));  // as the kernel's roundings (log_ratio_rounding.hpp)
    return arena.intern("ceil", x, {}, "", {arena.nodes[x[0]].facts.finite, false, false});
  }
  // Reference round (half to even), floor, trunc and the kernel's cvt.rni/rmi/rzi/rpi of a
  // floating value to its own type (PtxRoundIntegral; the mode is its one rounding modifier):
  // the same exact integral roundings (round_integral), so equal roundings of equal values agree.
  if ((name == "Round" || name == "Floor" || name == "Trunc" || name == "PtxRoundIntegral") &&
      x.size() == 1 && floating(t)) {
    char mode = name == "Round" ? 'n' : name == "Floor" ? 'm' : name == "Trunc" ? 'z' : 0;
    if (name == "PtxRoundIntegral") {
      static const std::regex modifier(R"(\.(rni|rzi|rmi|rpi)(\.|\s|$))");
      std::smatch found;
      if (!std::regex_search(attr, found, modifier)) throw Unsupported("integral rounding mode missing: " + attr);
      mode = found[1].str()[1] == 'n' ? 'n' : found[1].str()[1] == 'z' ? 'z' : found[1].str()[1] == 'm' ? 'm' : 'p';
    }
    return round_integral(x[0], mode);
  }
  // Reference log2 (aten.log2): the exact base-2 logarithm, as PtxLog2 under ideal_real.
  if (name == "Log2") {
    if (!ideal || !floating(t)) throw Unsupported("real Log2 requires ideal_real floating expression");
    return arena.logarithm(x.at(0), true);
  }
  // Reference asin (aten.asin): an exact function node, finite on a finite argument proved
  // inside [-1, 1]; equal only to the same function on the other side.
  if (name == "Asin" && x.size() == 1 && floating(t)) {
    const auto &b = arena.nodes[x[0]].bounds;
    const bool finite = arena.nodes[x[0]].facts.finite && b && b->first >= -1 && b->second <= 1;
    return arena.intern("asin", x, {}, "", {finite, false, false});
  }
  if (name == "Sqrt" || name == "ReciprocalSqrt" || name == "Sin" ||
      name == "Cos" || name == "Exp" || name == "Tanh" || name == "Erf") {
    bool finite = std::all_of(x.begin(), x.end(),
                              [&](Id z) { return arena.nodes[z].facts.finite; });
    // A guarded nonnegative argument such as sqrt(softplus(x)) with softplus = x for x > 20 else
    // log1p(exp(x)) is proved nonnegative by the Select's own facts (Arena::select, rule guarded sign of the
    // compared value).
    if (name == "Sqrt" && arena.nodes[x[0]].facts.finite && !arena.nodes[x[0]].facts.nn && arena.nodes[x[0]].bounds &&
        arena.nodes[x[0]].bounds->first >= 0) {
      // A finite argument with a proved lower bound >= 0 (e.g. -2 log u with the logarithm bounds of
      // Arena::logarithm for u <= 1) is nonnegative: its square root is finite. Exact. O(1).
      ++arena.stats["bounded_nonnegative_sqrt_arguments"];
    } else if (name == "Sqrt") finite &= arena.nodes[x[0]].facts.nn;
    // rsqrt needs a positive argument: its Facts, or the one-pass variance bound over Folds and
    // explicit sums (variance_definedness.hpp), computed only where the Facts do not decide it. Fold
    // instances for its rule (d) are rebuilt from existing reads only (at most 256 nodes each).
    if (name == "ReciprocalSqrt")
      finite = finite && arena_variance_positivity(arena, x[0], [&](Id body, Id var, const Z &u) {
        return instantiate(body, var, arena.constant(Q(u)), true, 256);
      }) == Positivity::positive;
    bool pos = finite && (name == "ReciprocalSqrt" || name == "Exp" ||
                         (name == "Sqrt" && arena.nodes[x[0]].facts.pos));
    bool nn = pos || (finite && name == "Sqrt");
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return arena.intern(name, x, {}, "", {finite, pos, nn});
  }
  throw Unsupported("operation " + name + " [" + attr + "]; type="+t+
      "; arity="+std::to_string(x.size()));
}

inline auto Importer::make(const RawNode &n, const std::vector<Id> &x, const Env &ctx,
        const Env &body) -> Id {
  if (auto leaf = make_leaf(n, x, ctx)) return *leaf;
  if (n.kind == "Fold") return make_fold(n, x, body);
  if (n.kind != "Operation")
    throw Unsupported("node kind " + n.kind);
  if (n.attributes.find("saturat") != n.attributes.npos)
    throw Unsupported("arithmetic saturation is not ideal-real identity");
  if (auto operation = make_integer_operation(n, x, ctx, body)) return *operation;
  return make_floating_operation(n, x, ctx);
}

} // namespace rg
