#pragma once
#include "importer.hpp"
#include "log_ratio_rounding.hpp"

namespace rg {

// The layout mapping below reads each source coordinate as (offset / stride_j) mod extent_j, the
// digits of a dense source layout only. A strided source layout (nested_layouts, which holds the
// dominant ones too) is refused: with padding, e.g. strides [1536, 256, 2] for shape [7, 4, 128],
// that formula maps offset 1536 to (1, 2, 0) instead of (1, 0, 0) and padding bytes to elements.
// An identity layout (target strides = source strides, dense) is never strided.
inline auto Importer::canonical_packed_slice(Id source,unsigned lo,unsigned count) -> std::optional<PackedDecodePass::Bits> {
  const auto &read=arena.nodes[source];
  if(read.op!="readbits" || read.args.size()!=1 || !count || count>4 ||
     lo%8+count>8 || Q(lo+count)>read.data[0] ||
     !side_inputs.contains("layouts") || !side_inputs["layouts"].contains(read.tag) ||
     !packed_dense_layouts.contains(read.tag) || nested_layouts.contains(read.tag))return {};
  const auto &layout=side_inputs["layouts"][read.tag];
  unsigned bytes=layout["element_bytes"].get<unsigned>();
  if(!bytes)return {};
  Id off=arena.sub(read.args[0],arena.constant(jq(layout.value("source_offset",J(0)))));
  Z extent=bytes;
  for(size_t j=0;j<layout["shape"].size();++j)
    extent+=(jq(layout["shape"][j]).numerator()-1)*jq(layout["source_strides_bytes"][j]).numerator();
  auto bounds=arena.nodes[off].bounds;
  // Establish coverage of the original load, not merely its selected nibble.
  // Unknown accesses retain the original expression and no new assumptions.
  if(!bounds || bounds->first<0 || bounds->second+Q((read.data[0].numerator()+7)/8)>Q(extent))return {};
  Id selected=arena.add({off,arena.constant(lo/8)});
  if(packed_identity_layouts.contains(read.tag)) {
    // Same dense coordinates: no need to decompose and reassemble each axis.
    Id byte_address=arena.add({selected,arena.constant(jq(layout.value("target_offset",J(0))))});
    Id bit_address=arena.add({arena.mul({arena.constant(8),byte_address}),arena.constant(lo%8)});
    ++arena.stats["packed_slice_identity_mappings"];
    return PackedDecodePass::Bits{mapped_name(side_inputs,"allocations",read.tag),bit_address,count};
  }
  const auto &target=layout.contains("target_strides_bytes")?layout["target_strides_bytes"]:layout["source_strides_bytes"];
  std::vector<Id> terms{arena.constant(jq(layout.value("target_offset",J(0)))),arena.imod(selected,Z(bytes))};
  for(size_t j=0;j<layout["shape"].size();++j) {
    Id coordinate=arena.imod(arena.idiv(selected,jq(layout["source_strides_bytes"][j]).numerator()),jq(layout["shape"][j]).numerator());
    terms.push_back(arena.mul({arena.constant(jq(target[j])),coordinate}));
  }
  Id bit_address=arena.add({arena.mul({arena.constant(8),arena.add(terms)}),arena.constant(lo%8)});
  ++arena.stats["packed_slice_layout_mappings"];
  return PackedDecodePass::Bits{mapped_name(side_inputs,"allocations",read.tag),bit_address,count};
}

// The typed element of a raw 32-bit input word: one aligned, covered 4-byte element of an
// allocation the other side reads under exactly one 32-bit integer type (s32 or u32), built by
// typed_read (layout, alignment, extent and contract checks), as typed_word_predicate does. The
// element is congruent to the raw word modulo 2^32 (both hold the element's bits). O(rank).
inline std::optional<Id> raw_word_element(Importer &im, Id word) {
  Arena &a = im.arena;
  if (!a.raw_word32(word)) return {};
  const std::string raw = a.nodes[word].tag;
  const Id offset = a.nodes[word].args[0];
  if (!im.side_inputs.contains("layouts") || !im.side_inputs["layouts"].contains(raw) ||
      im.side_inputs["layouts"][raw].value("element_bytes", 0u) != 4u) return {};
  const auto paired = im.paired_integer_reads.find(mapped_name(im.side_inputs, "allocations", raw));
  if (paired == im.paired_integer_reads.end() || paired->second.size() != 1) return {};
  try {
    const Id element = im.typed_read(raw, offset, *paired->second.begin(), true);
    if (a.raw_word32(element)) return {};
    return element;
  } catch (const Unsupported &) {
    return {};
  }
}

// The typed element of a raw 64-bit input word: one aligned, covered 8-byte element of an allocation
// the other side reads under exactly one 64-bit integer type (s64 or u64; paired_integer_reads64),
// built by typed_read (layout, alignment, extent and contract checks), as raw_word_element does for
// 32-bit words. The element is congruent to the raw word modulo 2^64 (both hold the element's bits).
// O(rank).
inline std::optional<Id> raw_word64_element(Importer &im, Id word) {
  Arena &a = im.arena;
  const auto &n = a.nodes[word];
  if (n.op != "readbits" || n.args.size() != 1 || n.data.size() != 1 || n.data[0] != 64) return {};
  const std::string raw = n.tag;
  const Id offset = n.args[0];
  if (!im.side_inputs.contains("layouts") || !im.side_inputs["layouts"].contains(raw) ||
      im.side_inputs["layouts"][raw].value("element_bytes", 0u) != 8u) return {};
  const auto paired = im.paired_integer_reads64.find(mapped_name(im.side_inputs, "allocations", raw));
  if (paired == im.paired_integer_reads64.end() || paired->second.size() != 1) return {};
  try {
    const Id element = im.typed_read(raw, offset, *paired->second.begin(), true);
    const auto &e = a.nodes[element];
    if (e.op == "readbits" || !e.facts.finite || !a.known_bits(element).integer) return {};
    return element;
  } catch (const Unsupported &) {
    return {};
  }
}

// Rule (raw words under a truncation): the low w <= 32 bits of a sum keep their value when a term
// c * u with an integer c and a raw 32-bit input word u is replaced by c * e, e the word's typed
// element (raw_word_element): e = u modulo 2^32, so c e = c u modulo 2^32, a multiple of 2^w. The
// result is only valid under the truncation, which the caller applies. Unchanged when no term is
// such a word. O(terms * rank).
inline Id congruent_typed_words(Importer &im, Id x, unsigned w) {
  Arena &a = im.arena;
  if (w == 0 || w > 32) return x;
  const auto ts = a.terms(x);
  bool changed = false;
  std::vector<Id> rs;
  for (const auto &[t, c] : ts) {
    Id term = t;
    if (c.denominator() == 1)
      if (const auto element = raw_word_element(im, t)) { term = *element; changed = true; }
    rs.push_back(a.mul({a.constant(c), term}));
  }
  if (!changed) return x;
  ++a.stats["congruent_typed_words"];
  return a.add(std::move(rs));
}

inline auto Importer::typed_integer_fact(Id value, const std::string &type) -> Id {
  // Preserve an existing declared integer type at its producer; this is
  // not inferred from a numeric range and adds no input assumption.
  if (!floating(type) && type != "pred" &&
      (type.starts_with("s") || type.starts_with("u") || type.starts_with("b"))) {
    packed_decoders.known_integers.insert(value);
    fp4_boundaries.known_integers.insert(value);
  }
  return value;
}

inline auto Importer::typed_read(const std::string &raw, Id offset, const std::string &t, bool require_valid) -> Id {
  if(t=="e8m0" || t=="ue8m0")return typed_e8m0_input(raw,offset);
  if (t == "ue4m3") return typed_ue4m3_input(raw, offset);
  std::string alloc = mapped_name(side_inputs, "allocations", raw);
  if (!side_inputs.contains("layouts") || !side_inputs["layouts"].contains(raw))
    throw Unsupported("missing input layout " + raw);
  const auto &l = side_inputs["layouts"][raw];
  Id off = arena.sub(offset, arena.constant(jq(l.value("source_offset", J(0)))));
  unsigned bytes = l["element_bytes"];
  // Rule (low word of a bounded integer element): an integer read narrower than an integer
  // element, at the element's first byte (its low bytes, little endian), equals the element when
  // the element's declared range (input contract, e.g. tensor_properties bounds of an int64 index)
  // fits the narrow type: the low w bits of v read as s<w> (u<w>) are v for v in the s<w> (u<w>)
  // range. The element read applies and records that premise. O(1) plus one element read.
  if (width(t) < 8 * bytes && (t.starts_with("s") || t.starts_with("u")) && 8 * bytes <= 64 && contract &&
      arena.imod(off, bytes) == arena.zero) {
    const unsigned w = width(t);
    const Q low = t.starts_with("s") ? -Q(pow2(w - 1)) : Q(0);
    const Q high = t.starts_with("s") ? Q(pow2(w - 1) - 1) : Q(pow2(w) - 1);
    for (const char *sign : {"s", "u"}) {
      const std::string wide = sign + std::to_string(8 * bytes);
      if (!contract->find(alloc, wide)) continue;
      const Id element = typed_read(raw, offset, wide, require_valid);
      const auto &range = arena.nodes[element].bounds;
      if (range && range->first >= low && range->second <= high) {
        ++arena.stats["bounded_low_word_reads"];
        return typed_integer_fact(element, t);
      }
    }
  }
  // Rule (integer word over narrower integer elements): a w-bit integer read at an element
  // boundary of a layout of b-byte elements (w a multiple of 8b, at most 64) is the little-endian composition of
  // the w / 8b consecutive elements it covers, each read as u<8b> (the same typed reads as any other read of
  // them): sum_i e_i 2^(8b i), and for a signed type the two's-complement reading
  // select(sum >= 2^(w-1), sum - 2^w, sum) (the spelling of a reference that rebuilds an int16 from its two
  // bytes). Exact. O(w / 8b) element reads.
  if (width(t) > 8 * bytes && width(t) <= 64 && width(t) % (8 * bytes) == 0 && (t.starts_with("s") || t.starts_with("u")) &&
      arena.imod(off, bytes) == arena.zero) {
    const unsigned w = width(t), parts = w / (8 * bytes);
    const std::string element = "u" + std::to_string(8 * bytes);
    std::vector<Id> terms;
    for (unsigned i = 0; i < parts; ++i)
      terms.push_back(arena.mul({arena.constant(Q(pow2(8 * bytes * i))),
                             typed_read(raw, arena.add({offset, arena.constant(Q(Z(i) * bytes))}), element, require_valid)}));
    Id value = arena.add(std::move(terms));
    if (t.starts_with("s"))
      value = arena.select(arena.compare("ge", value, arena.constant(Q(pow2(w - 1)))), arena.sub(value, arena.constant(Q(pow2(w)))), value);
    ++arena.stats["composed_integer_word_reads"];
    return typed_integer_fact(value, t);
  }
  if (width(t) != 8 * bytes)
    throw Unsupported(
        "typed input interpretation crosses logical storage elements: " +
        alloc + " " + t);
  // An exact digit certificate is applied before extent and typed-coordinate
  // construction. All enclosing strides must respect the last-axis span;
  // packed lanes arrive here separately with their exact byte displacement.
  if (floating(t) && bytes == 2 && xor_coordinates.eligible(off) && !l["shape"].empty() &&
      jq(l["source_strides_bytes"].back()) == Q(bytes)) {
    Q last = jq(l["shape"].back());
    if (last == 64 || last == 128) {
      Z span = Z(bytes) * last.numerator();
      bool aligned = true;
      for (size_t j = 0; j + 1 < l["shape"].size(); ++j)
        if (modz(jq(l["source_strides_bytes"][j]).numerator(), span) != 0) aligned = false;
      if (aligned) off = xor_coordinates.address(off, bytes, last == 64 ? 6 : 7);
    }
  }
  Id remainder = arena.imod(off, bytes);
  if (remainder != arena.zero)
    throw Unsupported("Could not prove that the input read is element-aligned",
                      "input_alignment_not_proven",
                      {{"allocation",alloc},{"element_bytes",bytes},
                       {"offset_expression",arena.render(off,3)},{"remainder_expression",arena.render(remainder,3)}});
  Z extent = bytes;
  for (size_t j = 0; j < l["shape"].size(); ++j)
    extent += (jq(l["shape"][j]).numerator() - 1) *
              jq(l["source_strides_bytes"][j]).numerator();
  auto b = arena.nodes[off].bounds;
  bool valid = b && b->first >= 0 &&
      b->second + Q(std::max(1u, width(t) / 8)) <= Q(extent);
  // The offset's exact range over its coordinates' domain (enumerated_range) when its interval
  // bounds do not establish the extent.
  if (!valid)
    if (const auto range = [&] {
          if (auto it = enumerated_ranges.find(off); it != enumerated_ranges.end()) return it->second;
          auto exact = enumerated_range(arena, off, enumerated_range_budget);
          // The exact-point pass only for an offset with a logarithm, on its own budget (separate
          // from the base pass's budget and results).
          uint64_t point_budget = enumerated_range_budget;
          if (!exact && has_logarithm(arena, off) && (exact = enumerated_range(arena, off, point_budget, true)))
            ++arena.stats["enumerated_exact_point_ranges"];
          return enumerated_ranges.emplace(off, exact).first->second;
        }();
        range && range->first >= 0 && range->second + Q(std::max(1u, width(t) / 8)) <= Q(extent)) {
      valid = true;
      ++arena.stats["enumerated_extent_proofs"];
    }
  // A nested strided layout: the offset must be a multiple of the innermost stride and each
  // inner digit below its axis's extent x stride (the outermost digit is bounded by the
  // extent above); then its digits are the element's coordinates. O(rank) Arena terms.
  std::vector<Id> nested_coordinates;
  if (const auto nested = nested_layouts.find(raw); valid && nested != nested_layouts.end()) {
    const auto &axes = nested->second;
    nested_coordinates.assign(l["shape"].size(), arena.zero);
    if (dominant_layouts.contains(raw)) {
      // Greedy digits from the largest stride: each remainder must lie below its axis's
      // extent x stride, and the last remainder must be zero. O(rank) Arena terms.
      Id rest = off;
      for (size_t j = axes.size(); valid && j-- > 0;) {
        const auto &bound = arena.nodes[rest].bounds;
        if (j + 1 < axes.size() &&
            (!bound || bound->first < 0 || bound->second >= Q(axes[j].stride * axes[j].count))) valid = false;
        nested_coordinates[axes[j].dim] = arena.idiv(rest, axes[j].stride);
        rest = arena.imod(rest, axes[j].stride);
      }
      if (rest != arena.zero) valid = false;
    } else {
      if (!axes.empty() && arena.imod(off, axes.front().stride) != arena.zero) valid = false;
      for (size_t j = 0; valid && j < axes.size(); ++j) {
        Id digit = off;
        if (j + 1 < axes.size()) {
          digit = arena.imod(off, axes[j + 1].stride);
          const auto &bound = arena.nodes[digit].bounds;
          if (!bound || bound->first < 0 || bound->second >= Q(axes[j].stride * axes[j].count)) valid = false;
        }
        nested_coordinates[axes[j].dim] = arena.idiv(digit, axes[j].stride);
      }
    }
  }
  if (!valid) {
    if(require_valid || l.value("target_strides_bytes",l["source_strides_bytes"]) != l["source_strides_bytes"])
      throw Unsupported("input offset range not established for layout/constraint: " + alloc);
    unresolved_accesses.emplace(alloc,offset);
    ++arena.stats["symbolic_byte_reads_without_extent_proof"];
    Id canonical=arena.add({off,arena.constant(jq(l.value("target_offset",J(0))))});
    Bounds storage;
    if(t.starts_with("s") || t.starts_with("u")) {
      unsigned bits=width(t);
      storage=t.starts_with("s")?Bounds(std::pair(Q(-pow2(bits-1)),Q(pow2(bits-1)-1))):Bounds(std::pair(Q(0),Q(pow2(bits)-1)));
    }
    // A separate interpretation tag prevents collisions with coordinate reads.
    // Object contracts deliberately do not apply outside established coverage.
    return typed_integer_fact(arena.read(alloc,{canonical},(floating(t)?"real:byte-address:":"byte-address:")+t,storage),t);
  }
  std::vector<Id> coords=std::move(nested_coordinates);
  if (coords.empty())
    for (size_t j = 0; j < l["shape"].size(); ++j)
      coords.push_back(
          arena.imod(arena.idiv(off, jq(l["source_strides_bytes"][j]).numerator()),
                 jq(l["shape"][j]).numerator()));
  if (floating(t) && !ideal)
    throw Unsupported("non-ideal numeric input");
  Bounds bound = ranges.contains(alloc) ? ranges[alloc] : Bounds{};
  if (!bound && !floating(t) && (t.starts_with("s") || t.starts_with("u"))) {
    unsigned bits = width(t);
    bound = t.starts_with("s") ? Bounds(std::pair(Q(-pow2(bits-1)), Q(pow2(bits-1)-1)))
                                : Bounds(std::pair(Q(0), Q(pow2(bits)-1)));
  }
  if (contract) if (const auto *rule = contract->find(alloc,t); rule && region_covers(rule->region,raw,coords,width(t)/8)) {
    Bounds effective=rule->range;
    if(!effective && bound && (rule->lower || rule->upper))
      effective=std::pair(rule->lower.value_or(bound->first),rule->upper.value_or(bound->second));
    if (effective) {
      auto incoming=*effective;
      if (bound) incoming={std::max(bound->first,incoming.first),std::min(bound->second,incoming.second)};
      if(incoming.first>incoming.second) throw Unsupported("conflicting input ranges: "+alloc);
      bound=incoming;
    }
    consumed_contracts.emplace(alloc,t);
    contract->applied.emplace(side,alloc,t);
  } else if (contract && (t.starts_with("u") || t.starts_with("s")) && width(t) == 8 * bytes && bytes <= 4 &&
             jq(l.value("source_offset", J(0))) == 0) {
    // Rule (bytes of a small wide integer): the object's declared range [lo, hi] of a wider
    // integer type W (whole object, an input-contract premise, e.g. tensor_properties of an int16 index tensor
    // bound as bytes) with 0 <= lo and hi < 2^(8b) fixes each of its b-byte elements: the one at offset
    // 0 mod W/8 (the low element, little endian) lies in [lo, hi], every other one is 0. Applied (and recorded as
    // that rule's use) only where this read's element is at a constant position inside its W-bit word. Exact
    // under the declared premise. O(widths).
    for (unsigned wide : {16u, 32u, 64u}) {
      if (wide <= 8 * bytes || wide % (8 * bytes)) continue;
      for (const char *sign : {"s", "u"}) {
        const std::string type = sign + std::to_string(wide);
        const auto *rule = contract->find(alloc, type);
        if (!rule || !rule->range || !rule->region.whole() || rule->range->first < 0 ||
            rule->range->second >= Q(pow2(8 * bytes))) continue;
        const auto position = arena.value(arena.imod(off, wide / 8));
        if (!position) continue;
        const Bounds byte = *position == 0 ? Bounds(*rule->range) : Bounds(std::pair(Q(0), Q(0)));
        if (bound) bound = std::pair(std::max(bound->first, byte->first), std::min(bound->second, byte->second));
        else bound = byte;
        if (bound->first > bound->second) throw Unsupported("conflicting input ranges: " + alloc);
        consumed_contracts.emplace(alloc, type);
        contract->applied.emplace(side, alloc, type);
        ++arena.stats["wide_integer_byte_premises"];
        goto byte_premise_done;
      }
    }
    byte_premise_done:;
  }
  // Bind fixed read-only inputs on both sides (see fixed_bits) only after the
  // ordinary identity, storage type, bounds and coordinate checks above;
  // never specialize by expression node ID.
  if(context)
    if(auto fixed=context->fixed_read(arena,alloc,t,coords,side!="left")) {
      require_fixed_in_range(alloc,*fixed,bound);
      return *fixed;
    }
  // Rule (singleton range): an element whose declared range (input contract or binding range, after
  // the checks above) is the single value v is v. Exact. O(1).
  if (bound && bound->first == bound->second) {
    ++arena.stats["singleton_range_reads"];
    return typed_integer_fact(arena.constant(bound->first), t);
  }
  return typed_integer_fact(arena.read(alloc, coords, floating(t) ? "real:" + t : t, bound),t);
}

inline auto Importer::reconstruct(const std::vector<Id> &xs) -> std::optional<Id> {
  if (xs.size() != 2)
    return {};
  for (unsigned j = 0; j < 2; ++j) {
    const auto &lo = arena.nodes[xs[j]];
    const auto &hi = arena.nodes[xs[1 - j]];
    if (hi.op != "mul" || hi.data != std::vector<Q>{Q(pow2(32))} ||
        hi.args.size() != 1 || lo.args.size() != 1)
      continue;
    const auto &h = arena.nodes[hi.args[0]];
    // The low half may name the source beneath a word: word(y, 32) is the low half of
    // S = word(y, v) for v >= 32, since 2^32 divides 2^v (y mod 2^v mod 2^32 = y mod 2^32).
    // Importer::word folds word(word(y, v), 32) to word(y, 32), so the split of S reads
    // lo = word(y, 32) and hi = floor(S / 2^32); S is then the common source. O(1).
    const bool low_of_high_source =
        h.args != lo.args && lo.op == "word" && lo.data == std::vector<Q>{Q(32)} && h.args.size() == 1 &&
        arena.nodes[h.args[0]].op == "word" && arena.nodes[h.args[0]].args == lo.args &&
        arena.nodes[h.args[0]].data.size() == 1 && arena.nodes[h.args[0]].data[0] >= Q(32);
    if (h.args != lo.args && !low_of_high_source)
      continue;
    const Id source = low_of_high_source ? h.args[0] : lo.args[0];
    if (lo.op == "extractbits" && lo.data == std::vector<Q>{Q(0), Q(32)} &&
        h.op == "extractbits" && h.data == std::vector<Q>{Q(32), Q(32)}) {
      ++arena.stats["exact_word_reconstruction"];
      return unwrap(word(source, 64), 64);
    }
    // The same split in arithmetic form (a u64 shifted right by 32 and
    // truncated to u32): x mod 2^32 + 2^32*floor(x/2^32) = x for every
    // integer x, so the sum is congruent to x modulo 2^64.
    if (lo.op == "word" && lo.data == std::vector<Q>{Q(32)} &&
        h.op == "idiv" && h.data == std::vector<Q>{Q(pow2(32))} &&
        arena.known_bits(source).integer) {
      ++arena.stats["exact_word_arithmetic_reconstruction"];
      return unwrap(word(source, 64), 64);
    }
  }
  return {};
}

inline auto Importer::mask32(Id x, uint32_t mask) -> Id {
  std::vector<Id> pieces;
  for_each_bit_run(mask, [&](unsigned lo, unsigned count) {
    pieces.push_back(arena.mul({arena.constant(Q(pow2(lo))), arena.imod(arena.idiv(x, pow2(lo)), pow2(count))}));
  });
  return arena.add(pieces);
}

inline auto Importer::byte_permute(Id x, Id y, unsigned control) -> Id {
  std::vector<Id> bytes;
  for (unsigned i = 0; i < 4; ++i) {
    unsigned selector = (control >> (4 * i)) & 15;
    unsigned lane = selector & 7;
    Id source = lane < 4 ? x : y;
    Id byte = arena.imod(arena.idiv(source, pow2(8 * (lane % 4))), Z(256));
    if (selector & 8) byte = arena.mul({arena.constant(255), arena.idiv(byte, Z(128))});
    bytes.push_back(arena.mul({arena.constant(Q(pow2(8 * i))), byte}));
  }
  return arena.add(bytes);
}

inline auto Importer::logic3_constants(Id x, uint32_t b, uint32_t c, unsigned lut) -> Id {
  uint32_t positive = 0, negative = 0, ones = 0;
  for (unsigned i = 0; i < 32; ++i) {
    unsigned index = (((b >> i) & 1u) << 1) | ((c >> i) & 1u);
    bool low = (lut >> index) & 1u, high = (lut >> (index + 4)) & 1u;
    if (low && high) ones |= uint32_t(1) << i;
    else if (high) positive |= uint32_t(1) << i;
    else if (low) negative |= uint32_t(1) << i;
  }
  // (x & positive) | ones with disjoint masks (e.g. lop3 0xEA, the dequantization idiom
  // (w & 0x00F000F0) | 0x64006400): keep each selected run a bounded bit field of x, so
  // the fields stay visible to typed slices and packed decoders. O(runs).
  if (negative == 0) {
    std::vector<Id> pieces{arena.constant(Q(Z(ones)))};
    for_each_bit_run(positive, [&](unsigned lo, unsigned count) {
      pieces.push_back(arena.mul({arena.constant(Q(pow2(lo))), arena.bit_slice(x, lo, count)}));
    });
    return arena.add(std::move(pieces));
  }
  return arena.add({arena.constant(Q(Z(ones) + Z(negative))), mask32(x, positive),
                arena.neg(mask32(x, negative))});
}

// A demanded integer quotient may discard a bounded low radix digit.
// Keep the proof at the typed import boundary: general Arena arithmetic and
// numerical real division do not acquire another address search.
inline auto Importer::integer_index_quotient(Id dividend, const Z &divisor,
                          unsigned work_limit) -> Id {
  unsigned budget = std::min(work_limit, PackedDecodePass::max_nodes);
  auto reduce_once = [&](Id operand, const Z &denominator) -> std::optional<Id> {
    const auto &node = arena.nodes[operand];
    if (!budget || node.op != "add" || node.args.size() > 8 || denominator <= 1 ||
        (denominator & (denominator - 1)) != 0) return {};
    auto result = packed_decoders.mixed_radix_quotient(operand, denominator, budget);
    if (result) ++arena.stats["input_index_radix_quotients"];
    return result;
  };
  auto first = reduce_once(dividend, divisor);
  Id result = first ? *first : arena.idiv(dividend, divisor);
  // Discarding a lane digit can expose another short quotient, such as
  // floor((8*k+head)/1024) after the byte lane was removed. Follow only the
  // returned root or direct quotient terms of a small Add, for four rounds
  // total. Every probe shares the original 32-unit transport budget.
  for (unsigned round = 1; round < 4 && budget; ++round) {
    const auto &node = arena.nodes[result];
    auto follow = [&](Id id) -> Id {
      const auto &part = arena.nodes[id];
      if (part.op != "idiv" || part.args.size() != 1 || part.data.size() != 1 ||
          part.data[0].denominator() != 1) return id;
      Z denominator = part.data[0].numerator();
      // Do not repeat an initial miss on an unchanged quotient.
      if (!first && part.args[0] == dividend && denominator == divisor) return id;
      auto next = reduce_once(part.args[0], denominator);
      if (!next || *next == id) return id;
      ++arena.stats["input_index_radix_followups"];
      return *next;
    };
    Id next = result;
    if (node.op == "idiv") next = follow(result);
    else if (node.op == "add" && node.args.size() <= 8 && node.args.size() == node.data.size()) {
      auto args = node.args; auto coefficients = node.data;
      bool changed = false;
      for (Id &argument : args) {
        Id rewritten = follow(argument);
        changed |= rewritten != argument;
        argument = rewritten;
      }
      if (changed) {
        std::vector<Id> terms;
        for (size_t j = 0; j < args.size(); ++j)
          terms.push_back(arena.mul({arena.constant(coefficients[j]), args[j]}));
        next = arena.add(std::move(terms));
      }
    }
    if (next == result) break;
    result = next;
  }
  return result;
}

} // namespace rg
