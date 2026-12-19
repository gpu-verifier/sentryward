#pragma once
#include "importer.hpp"
#include "constant_conversion.hpp"
#include "log_ratio_rounding.hpp"
#include <memory>
#include <unordered_map>

namespace rg {

// A bitcast of the sw-bit integer or bit value x (src) to the floating type dst (dw = sw bits): the
// rules that read x as an encoding of a dst value, tried in order; a bitcast no rule reads is refused.
inline auto Importer::bits_to_floating(Id x, const std::string &src, const std::string &dst, unsigned sw,
        unsigned dw) -> Id {
  if(src=="b32" && dst=="f32")
    if(auto found=power_bit_values.find(x);found!=power_bit_values.end()) {
      ++arena.stats["fp_idiom_numeric_replacements"];
      return found->second;
    }
  const auto &n = arena.nodes[x];
  // A floating source holds a real value, not its bits: every rule below would read the value
  // (or its bounds) as a bit pattern. Only zero has known bits (all zero, or only the sign set),
  // which read as zero in every IEEE-style format; any other value is refused.
  if (floating(src)) {
    if (n.op == "const" && n.data[0] == 0) return arena.zero;
    throw Unsupported("bitcast to floating is not a numeric conversion: " + src + " -> " + dst);
  }
  if(dst=="e2m1" && src=="b4") {
    if(!ideal)throw Unsupported("FP4 numerical interpretation requires ideal_real");
    auto bounds=n.bounds;
    if(!n.facts.finite || !bounds || bounds->first<0 || bounds->second>15 ||
       (n.op=="const" && n.data[0].denominator()!=1))
      throw Unsupported("FP4 payload outside four-bit storage");
    ++arena.stats["exact_e2m1_decodes"];
    if(auto it=typed_fp4_values.find(x);it!=typed_fp4_values.end()) {
      ++arena.stats["typed_e2m1_decode_cache_hits"];
      return it->second;
    }
    // The explicit b4->e2m1 edge already defines the sixteen-value decoder.
    // Transport only proves which four stored bits it consumes, including
    // full original-load extent and canonical layout checks in the mapper.
    auto mapper=[&](Id source,unsigned lo,unsigned count) {
      return canonical_packed_slice(source,lo,count);
    };
    if(auto slice=fp4_boundaries.transport(x,mapper);slice && slice->count==4)
      if(auto bits=fp4_boundaries.resolve(*slice,mapper);bits && bits->count==4) {
        Id payload=arena.intern("packedbits",{bits->address},{Q(4)},bits->allocation,
                            {true,false,true},std::pair(Q(0),Q(15)));
        Id decoded=arena.intern("decode_fp4",{payload},{},"",{true,false,false},
                            std::pair(Q(-6),Q(6)));
        typed_fp4_values.emplace(x,decoded);
        ++arena.stats["typed_e2m1_canonical_decodes"];
        return decoded;
      }
    // Non-storage payloads and unresolved provenance keep the exact
    // arithmetic interpretation; no storage identity is invented.
    Id fraction=arena.imod(x,2), exponent=arena.imod(arena.idiv(x,2),4);
    Id half=arena.mul({arena.constant(Q(1,2)),fraction});
    Id scale=arena.select(arena.compare("eq",exponent,arena.one),arena.one,
        arena.select(arena.compare("eq",exponent,arena.constant(2)),arena.constant(2),arena.constant(4)));
    Id magnitude=arena.select(arena.compare("eq",exponent,arena.zero),half,
        arena.mul({scale,arena.add({arena.one,half})}));
    Id decoded=arena.select(arena.compare("ge",x,arena.constant(8)),arena.neg(magnitude),magnitude);
    typed_fp4_values.emplace(x,decoded);
    return decoded;
  }
  // Decode IEEE binary32 bits, never numerically cast the integer payload.
  // Fixed-width work: no traversal of the producer DAG or host FP rounding.
  if (dst == "f32" && (src == "b32" || src == "u32" || src == "s32") &&
      n.op == "const") {
    const Q &value = n.data[0];
    Z lower = src == "s32" ? -pow2(31) : Z(0);
    Z upper = src == "s32" ? pow2(31) : pow2(32);
    if (value.denominator() != 1 || value.numerator() < lower ||
        value.numerator() >= upper)
      throw Unsupported(
          "binary32 bitcast payload outside source integer range");
    uint32_t bits =
        modz(value.numerator(), pow2(32)).convert_to<uint32_t>();
    if (((bits >> 23) & 255u) == 255u) {
      if((bits & 0x7fffffu)==0)return arena.infinity((bits>>31)?-1:1);
      throw Unsupported("NaN binary32 constant bitcast");
    }
    if (bits == 0x80000000u)
      throw Unsupported("negative-zero binary32 constant bitcast requires "
                        "signed-zero semantics");
    ++arena.stats["constant_binary32_bitcasts"];
    return arena.constant(ieee_value(bits, 32, 23));
  }
  // Exact binary64 literal decoding (e.g. a double constant materialized as b64 bits).
  if (dst == "f64" && sw == 64 && n.op == "const") {
    const Q &value = n.data[0];
    const bool signed_source = src.starts_with("s");
    if (value.denominator() != 1 || value < (signed_source ? -Q(pow2(63)) : Q(0)) ||
        value >= (signed_source ? Q(pow2(63)) : Q(pow2(64))))
      throw Unsupported("binary64 bitcast payload outside source integer range");
    const uint64_t bits = modz(value.numerator(), pow2(64)).convert_to<uint64_t>();
    if (((bits >> 52) & 2047u) == 2047u) {
      if ((bits & ((uint64_t(1) << 52) - 1)) == 0) return arena.infinity((bits >> 63) ? -1 : 1);
      throw Unsupported("NaN binary64 constant bitcast");
    }
    if (bits == (uint64_t(1) << 63))
      throw Unsupported("negative-zero binary64 constant bitcast requires signed-zero semantics");
    ++arena.stats["constant_binary64_bitcasts"];
    return arena.constant(ieee_value(bits, 64, 52));
  }
  // Exact binary16/BF16/FP8 literal decoding, including reduction sentinels.
  // A numeric cast of the integer payload would be incorrect. E5M2 has
  // IEEE infinities and NaNs; E4M3 has no infinity and one NaN pattern
  // per sign (S.1111.111), its other all-ones-exponent codes are finite.
  if((((dst=="f16" || dst=="bf16") && sw==16) || ((dst=="e5m2" || dst=="e4m3") && sw==8)) && n.op=="const") {
    const auto value=n.data[0];const bool signed_source=src.starts_with("s");
    const Z range=pow2(sw),half=range/2;
    const Z lowest=signed_source?Z(-half):Z(0),highest=signed_source?Z(half-1):Z(range-1);
    if(value.denominator()!=1 || value<Q(lowest) || value>Q(highest))
      throw Unsupported(std::to_string(sw)+"-bit floating payload outside source range");
    const unsigned bits=modz(value.numerator(),range).convert_to<unsigned>();
    const unsigned fraction_bits=dst=="f16"?10:dst=="bf16"?7:dst=="e5m2"?2:3;
    const unsigned max_exponent=(1u<<(sw-1-fraction_bits))-1;
    const unsigned exponent=(bits>>fraction_bits)&max_exponent, fraction=bits&((1u<<fraction_bits)-1);
    const unsigned sign=bits>>(sw-1);
    if(dst=="e4m3" ? exponent==max_exponent && fraction==(1u<<fraction_bits)-1 : exponent==max_exponent) {
      if(dst!="e4m3" && fraction==0)return arena.infinity(sign?-1:1);
      throw Unsupported("NaN "+std::to_string(sw)+"-bit floating constant bitcast");
    }
    if(bits==(1u<<(sw-1)))
      throw Unsupported("negative-zero "+std::to_string(sw)+"-bit floating constant bitcast requires signed-zero semantics");
    return arena.constant(ieee_value(bits,sw,fraction_bits));
  }
  if (n.op == "floatbits" && n.tag == dst && n.data[0] == Q(dw))
    return n.args[0];
  // Rule (raw E4M3 byte): 8 integer bits read as E4M3 that are, by exact transport (premise_scale_byte),
  // a storage byte of an object the E4M3 NaN case split covers are that byte's signed E4M3 value
  // (typed_e4m3_byte) under the split's case hypothesis, the same node as the reference's decoder of the
  // byte; the decode is one NaN decode site of the split (nan_edge). Before the typed-read rule below, which
  // would read such a byte as an opaque real: an object of the split is decoded from its bytes on both
  // sides. Objects outside the split keep the rules below. Exact. O(transport steps).
  if (dst == "e4m3" && sw == 8 && nan_case_objects)
    if (auto value = premise_scale_byte(x, "e4m3")) return *value;
  if (n.op == "readbits" && n.data[0] == Q(dw))
    return typed_read(n.tag, n.args[0], dst);
  if (n.op == "extractbits" && modz(n.data[0].numerator(), 8) == 0 &&
      n.data[1] == Q(dw)) {
    const auto &p = arena.nodes[n.args[0]];
    if (p.op == "readbits")
      return typed_read(
          p.tag, arena.add({p.args[0], arena.constant(n.data[0] / Q(8))}), dst);
  }
  // Packed BF16 lanes may first be sliced from a 64-bit load and shifted
  // under a 32-bit truncation. Recover exactly the contributing 16 bits.
  if(dst=="f32" && sw==32) {
    bool truncated=n.op=="word" && n.data[0]==Q(32);
    const auto &expanded=arena.nodes[truncated?n.args[0]:x];
    if(expanded.op=="mul" && expanded.args.size()==1 && expanded.data[0]==Q(65536)) {
      Id bits=expanded.args[0];auto bound=arena.nodes[bits].bounds;
      if(truncated || (bound && bound->first>=0 && bound->second<65536))
        if(auto slice=initial_bit_slice(bits,0,16)) {
          ++arena.stats["packed_bf16_lane_recoveries"];
          return cast(*slice,"u16","bf16",true);
        }
    }
  }
  // BF16 register expansion: zero-extend its bits and shift into f32's
  // high half. Recover the original numeric BF16 input, not an integer cast.
  if (dst == "f32" && sw == 32 && n.op == "mul" &&
      n.args.size() == 1 && n.data[0] == Q(65536)) {
    Id bits = n.args[0];
    auto bound = arena.nodes[bits].bounds;
    if (bound && bound->first >= 0 && bound->second < 65536)
      return cast(bits, "u16", "bf16", true);
  }
  // A BF16 power of two built in its exponent field, before the field decoders below
  // (they give the same value with an explicit fraction factor). f32/f16: at the end.
  if(dst=="bf16")if(auto power=exponent_field_power(x,src,dst,false))return *power;
  // Constructed BF16 values with fixed sign/exponent are affine in their
  // seven fraction bits. No approximate host float or instance enumeration.
  if (dst == "bf16")
    if (auto field = fixed_header_float(x, sw, dst)) return *field;
  if (dst == "bf16" && sw == 16 && n.bounds) {
    auto bound = *n.bounds;
    bool positive = bound.first >= 128 && bound.second < 32640;
    bool negative = bound.first >= 32896 && bound.second < 65408;
    if (positive || negative) {
      // Interval facts may cross an exponent boundary. Decode the field
      // exactly instead of assuming its exponent is constant.
      Id header = arena.idiv(x, Z(128));
      Id exponent = arena.sub(header, arena.constant(negative ? 390 : 134));
      Id significand = arena.add({arena.constant(128), arena.imod(x, Z(128))});
      return arena.mul({arena.constant(negative ? -1 : 1), significand, arena.exp2(exponent)});
    }
  }
  if(auto lane=floating_lane(x,dst))return *lane;
  // A bitcast of a selection is the selection of the alternatives'
  // bitcasts (both are bit patterns of the source type). Memoized per
  // selection node: O(distinct selections), depth-bounded.
  if(n.op=="select" && n.args.size()==3) {
    const auto key=std::tuple(x,src,dst);
    if(auto it=select_bitcasts.find(key);it!=select_bitcasts.end())return it->second;
    if(select_bitcast_depth>=select_bitcast_depth_limit)
      throw Unsupported("bitcast of nested selections exceeds depth limit");
    const Id p=n.args[0],t=n.args[1],f=n.args[2];
    ++select_bitcast_depth;
    struct Depth {unsigned& n;~Depth(){--n;}} depth{select_bitcast_depth};
    const Id yes=cast(t,src,dst,true),no=cast(f,src,dst,true);
    ++arena.stats["select_floating_bitcasts"];
    return select_bitcasts.emplace(key,arena.select(p,yes,no)).first->second;
  }
  // f16 and f32 fields, after the lane and selection rules. A bf16 field already took the same rule
  // above, before the bf16 range rule; it is not counted in fixed_header_float_bitcasts.
  if(dst!="bf16")
    if(auto field=fixed_header_float(x,sw,dst)) {
      ++arena.stats["fixed_header_float_bitcasts"];
      return *field;
    }
  if(auto power=exponent_field_power(x,src,dst,true))return *power;
  // After the rules above, which take precedence: a bit slice of a selection, then the selection rule.
  if(auto selection=sliced_selection(x,dw)) {
    ++arena.stats["sliced_selection_bitcasts"];
    return cast(*selection,src,dst,true);
  }
  // After every rule above: a symbolic lane of a packed record of same-type floating fields.
  if(auto value=dynamic_record_lane(x,dst,dw))return *value;
  // Rule (sign-cleared lane): the f16/bf16/f32 lane of an initial input word whose mask keeps
  // every bit of the lane except its sign bit (e.g. (w & 0x7FFF7FFF) read as halves) is the
  // absolute value of that typed element; a mask keeping the whole lane is the element. Exact
  // for the real values of the model. O(1).
  if((dst=="f16" || dst=="bf16" || dst=="f32") && !floating(src)) {
    Id inner=x;unsigned lo=0;
    if(n.op=="word" && n.args.size()==1 && n.data[0]==Q(dw))inner=n.args[0];
    else if(n.op=="extractbits" && n.args.size()==1 && n.data.size()==2 && n.data[1]==Q(dw) &&
            n.data[0].denominator()==1 && n.data[0]>=0) {
      inner=n.args[0];lo=n.data[0].numerator().convert_to<unsigned>();
    } else if(n.op=="idiv" && n.args.size()==1 && n.data.size()==1 && n.data[0].denominator()==1 &&
              n.data[0]>0 && (n.data[0].numerator()&(n.data[0].numerator()-1))==0) {
      // The top lane of a mask word: floor(w / 2^lo) is bits [lo, width) of w.
      const auto &mask=arena.nodes[n.args[0]];
      const unsigned shift=boost::multiprecision::msb(n.data[0].numerator());
      if(mask.op=="constant_bit_mask" && mask.data.size()==2 && mask.data[1]==Q(shift+dw)) {inner=n.args[0];lo=shift;}
    }
    const auto &m=arena.nodes[inner];
    if(inner!=x && m.op=="constant_bit_mask" && m.args.size()==1 && m.data.size()==2 &&
       m.data[0].denominator()==1 && m.data[0]>=0) {
      const Z lane=modz(m.data[0].numerator()/pow2(lo),pow2(dw));
      const Z magnitude=pow2(dw-1)-1;
      if(lane==magnitude || lane==pow2(dw)-1)
        if(auto slice=initial_bit_slice(m.args[0],lo,dw)) {
          const Id element=cast(*slice,"u"+std::to_string(dw),dst,true);
          ++arena.stats["sign_cleared_lane_bitcasts"];
          return lane==magnitude?arena.absolute(element):element;
        }
    }
  }
  // Rule (sign-flipped word): w-bit bits R xor 2^(w-1), in the importer's form
  // R + 2^(w-1) - 2^w floor(R / 2^(w-1)) with R an integer in [0, 2^w), read as a w-bit floating
  // format whose sign is its top bit (f16, bf16, f32, tf32, f64, e4m3, e5m2) is the negation of R
  // read as that format (e.g. a complex conjugate's imaginary operand). These encodings are
  // sign-magnitude: flipping the sign bit negates every value; both zeros are the real 0 and a NaN
  // pattern stays a NaN pattern, so R's own decode decides what is accepted. Exact. O(terms).
  if(dst=="f16" || dst=="bf16" || dst=="f32" || dst=="tf32" || dst=="f64" || dst=="e4m3" || dst=="e5m2")
    if(auto flipped=sign_flipped_word(x,dw)) {
      ++arena.stats["sign_flipped_lane_bitcasts"];
      return arena.neg(cast(*flipped,src,dst,true));
    }
  // Rule (symbolic lane split): a slice at a symbolic bit offset c0 + c*v of a word, with v an
  // integer of at most 8 values, is the selection over those values of the slices at constant
  // offsets; each lane then takes the rules above (e.g. the int4 magic-number dequantization
  // ((q & 0x000F000F) | 0x64006400) >> 16 i read as f16). Exact case split. O(values) casts.
  if(((n.op=="extractbits" && n.data.size()==2 && n.data[0]==0 && n.data[1]==Q(dw)) ||
      (n.op=="word" && n.data.size()==1 && n.data[0]==Q(dw))) && n.args.size()==1) {
    const auto &shifted=arena.nodes[n.args[0]];
    if(shifted.op=="word_shr" && shifted.args.size()==2 && !shifted.data.empty() && shifted.data[0].denominator()==1) {
      const Id word_value=shifted.args[0],shift=shifted.args[1];
      const Z width_bits=shifted.data[0].numerator();
      Q offset(0);Id variable=invalid;Q step(0);bool affine=true;
      for(const auto &[t,c]:arena.terms(shift)) {
        if(t==arena.one)offset+=c;
        else if(variable==invalid){variable=t;step=c;}
        else affine=false;
      }
      const auto &range=variable!=invalid?arena.nodes[variable].bounds:Bounds{};
      if(affine && variable!=invalid && range && step>0 && step.denominator()==1 && offset.denominator()==1 &&
         range->first.denominator()==1 && range->second.denominator()==1 && range->first>=0 &&
         range->second-range->first<8 && arena.known_bits(variable).integer &&
         offset+step*range->first>=0 && offset+step*range->second+Q(dw)<=Q(width_bits)) {
        // The lane at a constant bit k of W = sum c_i t_i (integer terms) as disjoint fields:
        // W = A + 2^k B + 2^(k+dw) C with A from the terms (and constant part) below bit k, B from
        // those at bits [k, k+dw), C the rest. A in [0, 2^k) and B in [0, 2^dw) make the lane B
        // (no carry into or out of it). Else the plain bit slice.
        // A 32-bit constant mask term is its runs of kept bits (mask32), each its own field.
        std::vector<Id> expanded_terms;
        for(const auto &[t,c]:arena.terms(word_value)) {
          const auto &tn=arena.nodes[t];
          Id term=t;
          if(tn.op=="constant_bit_mask" && tn.args.size()==1 && tn.data.size()==2 && tn.data[1]<=Q(32) &&
             tn.data[0].denominator()==1 && tn.data[0]>=0 && tn.data[0]<Q(pow2(32)))
            term=mask32(tn.args[0],tn.data[0].numerator().convert_to<uint32_t>());
          expanded_terms.push_back(arena.mul({arena.constant(c),term}));
        }
        const Id expanded=arena.add(expanded_terms);
        const auto lane_at=[&](unsigned k) -> Id {
          std::vector<Id> below,field;const Z unit=pow2(k),span=pow2(k+dw);
          for(const auto &[t,c]:arena.terms(expanded)) {
            if(c.denominator()!=1 || (t!=arena.one && !arena.known_bits(t).integer)) return arena.bit_slice(word_value,k,dw);
            const Z v=c.numerator();
            if(t==arena.one) {
              below.push_back(arena.constant(Q(modz(v,unit))));
              field.push_back(arena.constant(Q(modz(v,span)/unit)));
            } else if(modz(v,span)==0) continue;
            else if(modz(v,unit)==0) field.push_back(arena.mul({arena.constant(Q(v/unit)),t}));
            else below.push_back(arena.mul({arena.constant(c),t}));
          }
          const Id rest=arena.add(below),lane=arena.add(field);
          const auto &rb=arena.nodes[rest].bounds,&fb=arena.nodes[lane].bounds;
          const bool rest_ok=rest==arena.zero || (rb && rb->first>=0 && rb->second<Q(unit));
          if(rest_ok && fb && fb->first>=0 && fb->second<Q(pow2(dw))){++arena.stats["disjoint_field_lanes"];return lane;}
          return arena.bit_slice(word_value,k,dw);
        };
        Id result=invalid;bool complete=true;
        for(Z j=range->second.numerator();complete && j>=range->first.numerator();--j) {
          const Q bit=offset+step*Q(j);
          Id value=invalid;
          try{value=cast(lane_at(bit.numerator().convert_to<unsigned>()),src,dst,true);}
          catch(const Unsupported&){complete=false;break;}
          result=result==invalid?value:arena.select(arena.compare("eq",variable,arena.constant(Q(j))),value,result);
        }
        if(complete && result!=invalid){++arena.stats["symbolic_lane_split_bitcasts"];return result;}
      }
    }
  }
  // Rule (round-to-nearest of the low fraction bits of a value that has none):
  // bits = 2^k * (floor((floatbits_w(V) + c) / 2^k) mod M) with 0 <= c < 2^k, 2^k * M >= 2^w, read as
  // the same w-bit format as floatbits, e.g. the software tf32 rounding (x + 0x1000) & ~0x1FFF.
  // When V's encoding has its k low bits zero (zero_low_fraction_bits: V is a value of a
  // format with at most p - k significant bits and a subnormal spacing at least 2^k times the target's,
  // such as a widened bf16 or f16 element), floatbits(V) = 2^k q with q < 2^(w-k): the quotient is q, its
  // residue is q, and the bits are floatbits(V), i.e. the value V. Exact for every such V (no tf32
  // idealization is used). Values with nonzero low bits keep the refusal. O(1) plus the read check.
  if (!floating(src) && floating(dst) && sw == dw)
    if (auto same = rounded_low_fraction_identity(x, dst, dw)) return *same;
  // After the rules above, which take precedence: bits assembled from disjoint fields (bit_field_float).
  if (!floating(src))
    if (auto value = bit_field_float(x, dst, dw)) return *value;
  // After it: f32 / bf16 / f16 bits that are a function of one four-bit storage field through constant
  // lookup tables (PackedDecodePass::float_field_decode, a finite enumeration), e.g. an FP4 code
  // converted by byte-permute tables: the E2M1 decode of that field when the table is E2M1's.
  if (!floating(src) && ideal && (dst == "f32" || dst == "bf16" || dst == "f16")) {
    const unsigned f = dst == "f32" ? 23 : dst == "bf16" ? 7 : 10, e = dst == "f16" ? 5 : 8, bias = dst == "f16" ? 15 : 127;
    if (dw == f + e + 1) {
      auto mapper = [&](Id source, unsigned lo, unsigned count) { return canonical_packed_slice(source, lo, count); };
      if (auto value = fp4_boundaries.float_field_decode(x, mapper, dw, f, e, bias)) return *value;
    }
  }
  // After the rules above, which take precedence: the decode of an unsigned maximum of order-preserving encodings.
  if (dst == "f32" && sw == 32 && !floating(src))
    if (auto value = order_preserving_max_decode(*this, x)) return *value;
  throw Unsupported("bitcast to floating is not a numeric conversion: " + src + " -> " + dst,
                    "expression_form_unsupported", {{"bits", arena.render(x, 5)}});
}

inline auto Importer::cast(Id x, const std::string &src, const std::string &dst,
        bool bitcast) -> Id {
  if (src == dst)
    return x;
  if((src=="e8m0" || src=="ue8m0" || dst=="e8m0" || dst=="ue8m0") && bitcast) {
    if((dst=="e8m0" || dst=="ue8m0") && (src=="u8" || src=="b8"))
      if(auto value=premise_scale_byte(x,"e8m0")) {
        ++arena.stats["premise_e8m0_byte_bitcasts"];
        return *value;
      }
    throw Unsupported("raw E8M0 bitcast requires format/domain evidence");
  }
  if(dst=="e8m0" || dst=="ue8m0")throw Unsupported("E8M0 construction outside typed-input interpretation");
  // Typed input numerical interpretation is supported above.  A raw byte
  // bitcast has no established UE4M3 padding/NaN domain, and constructing new
  // UE4M3 values would require the specified quantization semantics.
  if ((src == "ue4m3" || dst == "ue4m3") && bitcast)
    throw Unsupported("raw UE4M3 bitcast requires explicit format/domain evidence");
  if (dst == "ue4m3")
    throw Unsupported("UE4M3 value construction is outside typed-input interpretation");
  if(src=="pred" && !bitcast &&
     ((floating(dst) && ideal) || dst.starts_with("u") || dst.starts_with("s"))) {
    auto bounds=arena.nodes[x].bounds;
    if(!bounds || bounds->first<0 || bounds->second>1)
      throw Unsupported("predicate conversion outside Boolean range");
    if(!floating(dst) && width(dst)<(dst.starts_with("s")?2u:1u))
      throw Unsupported("predicate conversion destination cannot represent one");
    return x;
  }
  unsigned sw = width(src), dw = width(dst);
  if (bitcast && sw != dw)
    throw Unsupported("bitcast changes width");
  if (floating(src) && floating(dst) && !bitcast) {
    if (!ideal)
      throw Unsupported("floating convert without ideal_real");
    return x;
  }
  if (floating(dst) && bitcast) return bits_to_floating(x, src, dst, sw, dw);
  if (floating(src)) {
    if (bitcast && sw == dw) {
      const Id bits = arena.intern("floatbits", {x}, {Q(sw)}, src, {true, false, true}, encoding_bounds(x, src, sw));
      // Rule (signed reading of a floating value's bits): a bitcast to a signed integer type (f32 -> s32, as in
      // setp.gt.s32 on a float register) reads the bits as a two's-complement integer, signed(bits, w): negative
      // exactly when the sign bit is set, as the integer bitcasts below read a signed destination. Exact; O(1)
      // (signed_word returns the bits unchanged when their bounds exclude the sign bit).
      if (dst.starts_with("s")) {
        ++arena.stats["signed_floating_bit_readings"];
        return arena.signed_word(bits, sw);
      }
      return bits;
    }
    // Rule (integral conversion): a numeric conversion to an integer type of a value that is an
    // integer inside the target's range is that integer under every rounding mode (e.g. a
    // reference's code computed as a float sum of 0/1 selections, then .to(torch.uint8)). The
    // range comes from Arena::storage_range. O(depth-bounded queries).
    // Integral: integral_value below.
    if (!bitcast && ideal && (dst.starts_with("u") || dst.starts_with("s")) && integral_value(x)) {
      const auto [lo, hi] = arena.storage_range(x);
      const Q low = dst.starts_with("s") ? -Q(pow2(dw - 1)) : Q(0);
      const Q high = dst.starts_with("s") ? Q(pow2(dw - 1) - 1) : Q(pow2(dw) - 1);
      if (lo && hi && *lo >= low && *hi <= high) {
        ++arena.stats["integral_float_conversions"];
        return x;
      }
    }
    throw Unsupported("float to integer/bit conversion: " + src + " -> " +
                      dst);
  }
  if (floating(dst)) {
    if (!ideal)
      throw Unsupported("integer to float exact mode");
    // An integer decoded field entering real arithmetic (cvt.rn.f32.s32 of a sign-extended nibble) is a
    // decoder boundary too (see the signed narrowing below). Exact; values outside
    // [-32, 32] are rejected at once.
    return normalize_packed_decoder(x);
  }
  if (dw < sw) {
    const auto &n = arena.nodes[x];
    if (n.op == "readbits")
      x = arena.bit_slice(x,0,dw);
    else if (n.op == "extractbits" && n.data[1] >= Q(dw))
      x = arena.intern("extractbits", n.args, {n.data[0], Q(dw)}, "",
                   {true, false, true}, std::pair(Q(0), Q(pow2(dw) - 1)));
    else
      x = word(x, dw);
  }
  if (dst.starts_with("s")) {
    if (auto read=initial_typed_bits(x,dst)) {
      ++arena.stats["signed_input_transport_reads"];
      return *read;
    }
    // A signed narrowing of a decoded field (a sign-extended nibble kept as s8) is a decoder boundary
    // too: the packed-decoder pass (normalize_packed_decoder, its exact sixteen-value proof) sees the
    // signed result, as it sees the results of arithmetic and selections. Its cheap
    // rejection keeps every value outside [-32, 32] unchanged.
    return normalize_packed_decoder(arena.signed_word(x, dw));
  }
  return word(x, dw);
}

// Integral: an integer constant, a comparison (0 or 1), an integral rounding (ceil, round_even),
// a clamp with integer ends of an integral value, a selection of integral arms, or a sum or product
// with integer coefficients of integral terms (depth 16), else known_bits. A rounding of an
// unbounded real may be +-inf: the callers also need a range (storage_range or a clamp).
inline auto Importer::integral_value(Id y, unsigned depth) -> bool {
  const auto &n = arena.nodes[y];
  if (const auto v = arena.value(y)) return v->denominator() == 1;
  if (depth >= 16) return false;
  // decode_s4: the signed INT4 decode of a four-bit field (packed_decode), an integer in [-8, 7].
  if (n.op == "compare" || n.op == "ceil" || n.op == "round_even" || n.op == "decode_s4") return true;
  if (n.op == "clamp" && n.args.size() == 1 && n.data.size() == 2)
    return n.data[0].denominator() == 1 && n.data[1].denominator() == 1 && integral_value(n.args[0], depth + 1);
  if (n.op == "select" && n.args.size() == 3) return integral_value(n.args[1], depth + 1) && integral_value(n.args[2], depth + 1);
  // A maximum is one of its operands (an infinite operand stays outside the integers: the callers
  // need a range). A minimum is -max(-x, ...), covered with the negation below.
  if (n.op == "max" && !n.args.empty())
    return std::all_of(n.args.begin(), n.args.end(), [&](Id z) { return integral_value(z, depth + 1); });
  // t * 2^-k for an integer t that is a multiple of 2^k (its low k bits are known zero, or the arena's
  // exact residue t mod 2^k is 0), e.g. an exponent field shifted down by a float scale: an integer.
  if (n.op == "mul" && n.args.size() == 1 && n.data.size() == 1 && n.data[0] > 0 && n.data[0].numerator() == 1 &&
      n.data[0].denominator() > 1) {
    const Z k = n.data[0].denominator();
    const Id t = n.args[0];
    if ((k & (k - 1)) == 0 && integral_value(t, depth + 1)) {
      const auto bits = arena.known_bits(t);
      if ((bits.integer && (bits.zero & (k - 1)) == k - 1) || arena.imod(t, k) == arena.zero) return true;
    }
  }
  // A Sum fold (initial + sum over the binder of the body) of an integral initial value and a body
  // integral at every binder value (structural: the binder is an integer variable).
  if (n.op == "fold" && n.tag == "Sum" && n.args.size() == 2 && n.data.size() == 2 && n.data[1].denominator() == 1 &&
      n.facts.finite) {
    const Id initial = n.args[0], body = n.args[1];  // copied: the queries may grow the arena
    return integral_value(initial, depth + 1) && integral_value(body, depth + 1);
  }
  if ((n.op == "add" || n.op == "mul") && n.facts.finite &&
      std::all_of(n.data.begin(), n.data.end(), [](const Q &c) { return c.denominator() == 1; }))
    return std::all_of(n.args.begin(), n.args.end(), [&](Id z) { return integral_value(z, depth + 1); });
  return arena.known_bits(y).integer;
}

// The integral rounding of real x (PTX cvt.rni/rzi/rmi/rpi of a floating value; aten round,
// trunc, floor, ceil): 'p' ceil(x) (the exact function node of the reference's Ceil), 'm'
// floor(x) = -ceil(-x), 'z' trunc(x) = x < 0 ? ceil(x) : floor(x), 'n' the nearest integer with
// ties to even (its own exact function node, round_even). Constants are folded exactly and an
// infinity is kept. O(1).
inline auto Importer::round_integral(Id x, char mode) -> Id {
  if (const auto v = arena.value(x)) {
    const Z f = floorq(*v);
    const Q r = *v - Q(f);
    Z result = f;
    if (mode == 'p') result = r == 0 ? f : f + 1;
    else if (mode == 'z') result = (*v < 0 && r != 0) ? f + 1 : f;
    else if (mode == 'n') result = r > Q(1, 2) || (r == Q(1, 2) && modz(f, 2) != 0) ? f + 1 : f;
    return arena.constant(Q(result));
  }
  if (arena.nodes[x].op == "infinity") return x;
  // Every integral rounding of an integer is that integer (and keeps an infinity), e.g. cvt.rzi of
  // fminf(255, fmaxf(0, nearbyint(v))). Exact. O(depth-bounded integral_value).
  if (integral_value(x)) {
    ++arena.stats["integral_rounding_identities"];
    return x;
  }
  // A ceil node of a finite y whose storage range (Arena::storage_range) is [lo, hi] lies in
  // [ceil(lo), ceil(hi)] (ceil is monotone): those bounds are attached, e.g. so that an index truncated
  // from a bounded float has a bounded address. O(one storage_range query).
  const auto ceil = [&](Id y) {
    if (const auto k = log_ratio_ceil(arena, y)) return arena.constant(Q(*k));  // exact at constant log ratios (log_ratio_rounding.hpp)
    Bounds bounds;
    if (arena.nodes[y].facts.finite) {
      const auto [lo, hi] = arena.storage_range(y);
      if (lo && hi) bounds = std::pair(Q(-floorq(-*lo)), Q(-floorq(-*hi)));
    }
    return arena.intern("ceil", {y}, {}, "", {arena.nodes[y].facts.finite, false, false}, bounds);
  };
  ++arena.stats["integral_roundings"];
  switch (mode) {
    case 'p': return ceil(x);
    case 'm': return arena.neg(ceil(arena.neg(x)));
    case 'z': {
      // trunc(x) is floor(x) for x >= 0 and ceil(x) for x <= 0: a storage range of one sign takes that
      // arm directly (both sides of a comparison build the same node). Exact.
      const auto [lo, hi] = arena.storage_range(x);
      if (lo && *lo >= 0) return arena.neg(ceil(arena.neg(x)));
      if (hi && *hi <= 0) return ceil(x);
      return arena.select(arena.compare("lt", x, arena.zero), ceil(x), arena.neg(ceil(arena.neg(x))));
    }
    case 'n': return arena.intern("round_even", {x}, {}, "", {arena.nodes[x].facts.finite, false, false});
  }
  throw Unsupported("unknown integral rounding mode");
}

inline auto Importer::edge_conversion(Id x, const std::string &conv, bool output) -> Id {
  if (conv.empty())
    return x;
  // The parse of the conversion string (its steps after the bit round trips below, split at ';', each
  // matched against the ZeroExtend form and the general step form) is a pure function of the string:
  // computed once per distinct string (conversion_steps) and replayed here, step by step, with the same
  // rules, statistics and refusals in the same order as parsing each step in place.
  bool cached = false;
  uint64_t partial = 0;
  std::shared_ptr<const ConversionSteps> parsed;
  try {
    parsed = conversion_steps(conv, cached, partial);
  } catch (...) {
    if (partial) arena.stats["scale_format_bit_round_trips"] += partial;
    throw;
  }
  if (cached) ++arena.stats["edge_conversion_parse_cache_hits"];
  if (parsed->round_trips) arena.stats["scale_format_bit_round_trips"] += parsed->round_trips;
  const auto &steps = parsed->steps;
  for (size_t j = 0; j < steps.size(); ++j) {
    const ConversionStep &step = steps[j];
    const std::string &part = step.part;
    // The fold packs byte parts into one word with ZeroExtend (indexed scalar packing): the source's
    // unsigned word, embedded unchanged. Exact when the destination holds 2^K - 1 (unsigned or bit of at
    // least K bits, signed of more); a signed source or a narrowing is refused.
    if (step.zero_extend) {
      const std::string &src = step.src, &dst = step.dst;
      const unsigned sw = width(src), dw = width(dst);
      if (dw < sw || (dst[0] == 's' && dw == sw))
        throw Unsupported("unsupported zero extension: " + part);
      x = word(x, sw);
      ++arena.stats["zero_extensions"];
      continue;
    }
    if (!step.parsed)
      throw Unsupported("unparsed edge conversion: " + part);
    const std::string &kind = step.kind, &attr = step.attr, &src = step.src, &dst = step.dst;
    // An e2m1 satfinite result read as its four bits is encoded exactly (e2m1_bits). The encoding
    // is total in its input, NaN and infinities included, so it needs no finiteness proof. Any
    // other use of the result keeps the saturation path below.
    if (ideal && attr == " rounding=nearest-even saturate_finite " && src == "f32" && dst == "e2m1") {
      if (j + 1 < steps.size() && steps[j + 1].parsed && steps[j + 1].kind == "Bitcast" &&
          steps[j + 1].attr.find_first_not_of(' ') == std::string::npos && steps[j + 1].src == "e2m1" &&
          steps[j + 1].dst == "u4") {
        x = e2m1_bits(x);
        ++j;
        continue;
      }
    }
    // Rule (truncating cast): a bare numeric Convert of a real to an integer type (no rounding and no
    // saturation attribute) is the C++ / ATen cast (Tensor.to(integer dtype), static_cast), which
    // truncates toward zero ([conv.fpint]); a value outside the destination's range is undefined there
    // and stays refused. A PTX float-to-integer cvt always carries an integer rounding modifier and
    // arrives as an integral rounding followed by the saturating Convert of the rule below, never in
    // this bare form. Exact: trunc(x) (round_integral 'z', as cvt.rzi), for x whose storage range
    // (Arena::storage_range) lies in (MIN - 1, MAX + 1), where trunc(x) lies in [MIN, MAX]; an integral
    // x is kept as it is. O(one storage_range query).
    if (ideal && kind == "Convert" && attr.find_first_not_of(' ') == std::string::npos && floating(src) &&
        (dst.starts_with("s") || dst.starts_with("u"))) {
      const unsigned dw = width(dst);
      const Q low = dst.starts_with("s") ? -Q(pow2(dw - 1)) : Q(0);
      const Q high = dst.starts_with("s") ? Q(pow2(dw - 1) - 1) : Q(pow2(dw) - 1);
      const auto [lo, hi] = arena.storage_range(x);
      if (lo && hi && *lo > low - 1 && *hi < high + 1) {
        if (!integral_value(x)) {
          x = round_integral(x, 'z');
          ++arena.stats["truncating_float_conversions"];
        } else ++arena.stats["integral_float_conversions"];
        continue;
      }
    }
    // Rule (integral saturation): the PTX float-to-integer cvt arrives as an integral rounding
    // followed by this saturating Convert (PTX ISA, cvt: float-to-integer conversions clamp to the
    // destination range by default). On an integral value it is clamp(x, MIN, MAX) exactly; an
    // infinity goes to the nearer end. NaN is outside the model. O(depth-bounded check).
    if (ideal && kind == "Convert" && attr == " saturate " && floating(src) &&
        (dst.starts_with("s") || dst.starts_with("u")) && integral_value(x)) {
      const unsigned dw = width(dst);
      const Q low = dst.starts_with("s") ? -Q(pow2(dw - 1)) : Q(0);
      const Q high = dst.starts_with("s") ? Q(pow2(dw - 1) - 1) : Q(pow2(dw) - 1);
      // A value whose storage range (Arena::storage_range) already lies in [MIN, MAX] is unchanged by
      // the clamp: kept as it is.
      const auto [lo, hi] = arena.storage_range(x);
      if (lo && hi && *lo >= low && *hi <= high) {
        ++arena.stats["inactive_integral_saturations"];
        continue;
      }
      x = arena.clamp(x, low, high);
      ++arena.stats["integral_saturating_conversions"];
      continue;
    }
    // Rule (finite saturation): cvt.rn.satfinite to an FP8/FP6/FP4 format is
    // the round-to-nearest conversion of clamp(y, -MAXNORM, MAXNORM) (PTX ISA, cvt: .satfinite clamps an
    // out-of-range or infinite result to the largest finite magnitude of the format). At an output it is
    // modelled as that clamp too; Arena::clamp sends an
    // infinite y to the nearer end and leaves a value whose bounds lie inside the range unchanged.
    // Intermediate uses keep the finiteness-checked form below. NaN is outside the model. O(1).
    // Rule (constant conversion): a floating -> floating Convert of an exact constant
    // is the value the hardware produces, the constant rounded to the destination with the step's own mode,
    // .ftz, .sat / .satfinite and overflow (convert_floating_constant, constant_conversion.hpp); on both sides
    // (PTX cvt, ATen .to). Only a constant that is a value of the source format is folded (a correctly rounded
    // operation whose exact result is representable returns it exactly; a constant that is no source value
    // came from exact folding of a rounded operation and is not its hardware value): the others, and the
    // cases convert_floating_constant keeps, keep the identity reading below. A conversion of a non-constant
    // is unchanged. O(digits of the constant).
    if (ideal && kind == "Convert" && src != dst && floating(src) && floating(dst) && arena.nodes[x].op == "const") {
      const auto c = convert_floating_constant(arena.nodes[x].data[0], src, dst, attr);
      if (c.outcome == ConstantConversion::folded) {
        ++arena.stats["constant_floating_conversion_folds"];
        x = c.infinity ? arena.infinity(c.infinity) : arena.constant(c.value);
        continue;
      }
      ++arena.stats[c.outcome == ConstantConversion::unrepresentable ? "constant_floating_conversion_unrepresentable"
                                                                 : "constant_floating_conversion_kept"];
    }
    const auto finite_saturation = saturation_maximum(attr, dst);
    if (finite_saturation && output && ideal && floating(src) &&
        mapping.value("output_value_semantics", "") == "ideal_real") {
      x = arena.clamp(x, -*finite_saturation, *finite_saturation);
      ++arena.stats["finite_saturation_output_clamps"];
      x = cast(x, src, dst, kind == "Bitcast");
      continue;
    }
    if (attr.find("saturat") != attr.npos &&
        !(output && floating(src) && floating(dst) &&
          mapping.value("output_value_semantics", "") == "ideal_real")) {
      if (!ideal || !floating(src) || !floating(dst))
        throw Unsupported("Saturation requires supported ideal-real floating semantics",
                          "saturation_semantics_unsupported",
                          {{"ideal_real",ideal},{"source_type",src},{"target_type",dst},{"conversion",part}});
      // cvt .sat limits the result to [0.0, 1.0] (PTX ISA, cvt): -inf becomes 0.
      if (attr == " saturate " && arena.neginf(x)) {
        ++arena.stats["saturated_negative_infinities"];
        x = cast(arena.zero, src, dst, kind == "Bitcast");
        continue;
      }
      if (!arena.nodes[x].facts.finite)
        throw Unsupported("Could not prove that the saturation input is finite",
                          "saturation_input_finiteness_not_proven",
                          {{"input_expression",arena.render(x,3)},{"source_type",src},{"target_type",dst},{"conversion",part}});
      Q lo, hi;
      if (attr == " saturate ") { lo = Q(0); hi = Q(1); }
      else if (finite_saturation) {
        lo = -*finite_saturation; hi = *finite_saturation;
      } else throw Unsupported("unsupported intermediate saturation mode: " + part);
      x = arena.neg(arena.maximum({arena.neg(arena.maximum({x,arena.constant(lo)})), arena.constant(-hi)}));
    }
    x = cast(x, src, dst, kind == "Bitcast");
  }
  return x;
}

// The four bits of cvt.rn.satfinite.e2m1 of a binary32 y, for every y. E2M1 has a sign, two
// exponent bits and one mantissa bit (magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6) and no infinity or
// NaN. NaN gives +MAXNORM, 0b0111. Otherwise bit 3 is the sign bit of y's binary32 encoding (also
// for results that round to zero and for saturated ones), and bits 0..2 are the code of |y|
// rounded to nearest even, saturated to MAXNORM 6 above. Of the midpoints, 0.25, 1.25, 2.5 and 5
// round down to the even code, 0.75, 1.75 and 3.5 round up to it. O(1).
inline auto Importer::e2m1_bits(Id y) -> Id {
  struct Midpoint { Q value; bool rounds_up; };
  static const Midpoint midpoints[] = {{Q(1, 4), false}, {Q(3, 4), true}, {Q(5, 4), false},
                                       {Q(7, 4), true}, {Q(5, 2), false}, {Q(7, 2), true},
                                       {Q(5), false}};
  const Id magnitude = arena.absolute(y);
  Id code = arena.zero;
  for (unsigned k = 0; k < std::size(midpoints); ++k)
    code = arena.select(arena.compare(midpoints[k].rounds_up ? "ge" : "gt", magnitude,
                              arena.constant(midpoints[k].value)),
                    arena.constant(Q(k + 1)), code, true);
  const Id word = cast(y, "f32", "u32", true);
  const Id sign = arena.compare("ne", arena.mul({arena.constant(Q(pow2(31))), arena.imod(arena.idiv(word, pow2(31)), 2)}),
                            arena.zero);
  ++arena.stats["e2m1_satfinite_encodings"];
  const Id bits = arena.select(arena.compare("ne", y, y), arena.constant(Q(7)),
                           arena.add({code, arena.mul({sign, arena.constant(Q(8))})}), true);
  // Integers for every y (the code and sign also surface as terms of a packing sum once a finite
  // y removes the NaN selection): word() may reduce their packing coefficients.
  packed_decoders.known_integers.insert({code, sign, bits});
  return bits;
}

// Rule (bit-field float): w-bit bits x read as f16, bf16 or f32 (f fraction bits, e exponent bits) where x is
// - a sum c0 + sum_i 2^k_i t_i of a constant c0 and nonnegative integer terms t_i with bounds [0, B_i], or an
//   OR of such sums whose possible bits are disjoint (within an OR each sum's term spans and constant bits
//   must be disjoint, so the OR is the sum), or
// - a constant mask of a word z, or a sum of such masked words with pairwise disjoint masks (their OR), shifted
//   down by 2^s or cut to its low w bits ((z & m) >> s, (z & m) mod 2^w), each run of m's kept bits a term
//   2^(lo - s) ((z >> lo) mod 2^count),
// with every term inside one field (sign bit w-1, exponent bits [f, w-1), fraction bits [0, f)); a bit-run term
// crossing a field boundary is split there. With no carry out of any field (fraction sum below 2^f, exponent
// sum E at most 2^e - 2, so no infinity or NaN, sign sum S at most 1), x = S 2^(w-1) + E 2^f + F exactly, so
// its value is (-1)^S 2^(E - bias) (1 + F / 2^f) for E >= 1 and (-1)^S 2^(1 - bias) F / 2^f for E = 0 (IEEE
// 754; a Select on E = 0 when E may be 0). E.g. an FP4 code spread into f16 or bf16 fields by masks, shifts and
// a header constant (dequantization twiddles). Anything else: none. O(terms + mask runs).
inline auto Importer::bit_field_float(Id x, const std::string &dst, unsigned w) -> std::optional<Id> {
  unsigned f = 0, e = 0, bias = 0;
  if (dst == "f16" && w == 16) { f = 10; e = 5; bias = 15; }
  else if (dst == "bf16" && w == 16) { f = 7; e = 8; bias = 127; }
  else if (dst == "f32" && w == 32) { f = 23; e = 8; bias = 127; }
  else return std::nullopt;
  if (!ideal) return std::nullopt;
  struct Piece { unsigned k; Id t; Z high; };
  std::vector<Piece> pieces;
  Z c0 = 0;
  const unsigned boundaries[] = {f, w - 1};
  // One spelling for a bit run of a nonnegative integer z: (z >> lo) mod 2^c, whether it was written with a
  // quotient or as extractbits(z, lo, n) (n >= c), so equal runs on both sides become one node. Exact.
  const auto bit_run = [&](Id t) -> Id {
    const auto &r = arena.nodes[t];
    Id inner = t;
    std::optional<unsigned> count;
    if (r.op == "imod" && r.args.size() == 1 && r.data.size() == 1) { count = PackedDecodePass::power_of_two(r.data[0]); inner = r.args[0]; }
    const auto &slice = arena.nodes[inner];
    if (slice.op != "extractbits" || slice.args.size() != 1 || slice.data.size() != 2 || slice.data[0].denominator() != 1 ||
        slice.data[1].denominator() != 1 || slice.data[0] < 0 || slice.data[1] <= 0 || slice.data[0] > 256 ||
        slice.data[1] > 256) return t;
    const unsigned lo = slice.data[0].numerator().convert_to<unsigned>(), n = slice.data[1].numerator().convert_to<unsigned>();
    const unsigned c = count ? std::min(*count, n) : n;
    const Id z = slice.args[0];
    if (!arena.known_bits(z).integer || !arena.nodes[z].bounds || arena.nodes[z].bounds->first < 0) return t;
    return arena.imod(arena.idiv(z, pow2(lo)), pow2(c));
  };
  // A run of `count` bits of z from bit lo, placed at bit k: one piece per field it touches.
  const auto run = [&](Id z, unsigned lo, unsigned count, unsigned k) {
    while (count) {
      unsigned take = count;
      for (unsigned b : boundaries)
        if (k < b && k + take > b) take = b - k;
      pieces.push_back({k, arena.imod(arena.idiv(z, pow2(lo)), pow2(take)), pow2(take) - 1});
      lo += take; k += take; count -= take;
    }
  };
  const auto &n = arena.nodes[x];
  Id masked = x;
  unsigned shift = 0;
  bool truncated = false;
  if (n.op == "idiv" && n.args.size() == 1 && n.data.size() == 1)
    if (auto bits = PackedDecodePass::power_of_two(n.data[0])) { masked = n.args[0]; shift = *bits; }
  // The low w bits of a masked word (word(z & m, w) or (z & m) mod 2^w): runs above bit w are cut off.
  if (((n.op == "word" && n.data.size() == 1 && n.data[0] == Q(w)) ||
       (n.op == "imod" && n.data.size() == 1 && n.data[0] == Q(pow2(w)))) && n.args.size() == 1) {
    masked = n.args[0];
    truncated = true;
  }
  // The masked words: one constant mask, or a sum of constant masks (coefficient 1) with pairwise disjoint masks,
  // which is their OR (no carries, so a shift or a cut distributes over the masks).
  std::vector<std::pair<Id, Z>> masks;
  const auto mask_of = [&](Id y) -> std::optional<std::pair<Id, Z>> {
    const auto &m = arena.nodes[y];
    if (m.op != "constant_bit_mask" || m.args.size() != 1 || m.data.size() != 2 || m.data[0].denominator() != 1 ||
        m.data[0] < 0 || m.data[0] >= Q(pow2(64))) return std::nullopt;
    return std::pair(m.args[0], m.data[0].numerator());
  };
  if (auto single = mask_of(masked)) masks.push_back(*single);
  else if (arena.nodes[masked].op == "add" && masked != x) {
    Z seen = 0;
    for (const auto &[t, c] : arena.terms(masked)) {
      const auto term = c == 1 ? mask_of(t) : std::nullopt;
      if (!term || (seen & term->second) != 0) { masks.clear(); break; }
      seen |= term->second;
      masks.push_back(*term);
    }
  }
  if (!masks.empty()) {
    for (const auto &[z, mask] : masks) {
      if (!arena.known_bits(z).integer || !arena.nodes[z].bounds || arena.nodes[z].bounds->first < 0) return std::nullopt;
      for (unsigned lo = 0; lo < 64;) {
        if (((mask >> lo) & 1) == 0) { ++lo; continue; }
        unsigned hi = lo;
        while (hi < 64 && ((mask >> hi) & 1) != 0) ++hi;
        // Bits [lo, hi) of z land at [lo - shift, hi - shift); those below the shift are discarded and those
        // at or above w + shift must be absent (x has w bits).
        const unsigned from = std::max(lo, shift);
        const unsigned to = truncated ? std::min(hi, w) : hi;
        if (from < to) {
          if (to > w + shift) return std::nullopt;
          run(z, from, to - from, from - shift);
        }
        lo = hi;
      }
    }
  } else if (masked != x) {
    return std::nullopt;
  } else {
    // A sum of terms, or an OR of such sums whose possible bits are disjoint (an OR of disjoint bits is
    // their sum). Within a sum under an OR every term's bit span (and the constant's bits) must be disjoint
    // too, so the possible bits of that sum are the union of the spans; a top-level sum may carry inside a
    // field (checked below). At most 8 levels.
    const std::function<bool(Id, unsigned, Z &, bool)> collect = [&](Id y, unsigned depth, Z &mask, bool disjoint) -> bool {
      if (depth > 8) return false;
      const auto &yn = arena.nodes[y];
      if (yn.op == "word_or" && yn.args.size() == 2 && yn.data.size() == 1 && yn.data[0] >= Q(w)) {
        const Id left = yn.args[0], right = yn.args[1];
        Z left_mask = 0, right_mask = 0;
        if (!collect(left, depth + 1, left_mask, true) || !collect(right, depth + 1, right_mask, true) ||
            (left_mask & right_mask) != 0)
          return false;
        mask |= left_mask | right_mask;
        return true;
      }
      for (const auto &[t, c] : arena.terms(y)) {
        if (c.denominator() != 1 || c <= 0) return false;
        if (t == arena.one) {
          if (disjoint && (mask & c.numerator()) != 0) return false;
          c0 += c.numerator(); mask |= c.numerator();
          continue;
        }
        const Z coefficient = c.numerator();
        if ((coefficient & (coefficient - 1)) != 0) return false;
        const unsigned k = unsigned(boost::multiprecision::msb(coefficient));
        const auto &b = arena.nodes[t].bounds;
        if (!b || b->first < 0 || b->second.denominator() != 1 || !arena.known_bits(t).integer || k >= w) return false;
        const Z high = b->second.numerator();
        if (high == 0) continue;
        const unsigned bits = unsigned(boost::multiprecision::msb(high)) + 1;
        const Z span = (pow2(bits) - 1) << k;
        if (disjoint && (mask & span) != 0) return false;
        mask |= span;
        bool crosses = false;
        for (unsigned bd : boundaries) crosses |= k < bd && k + bits > bd;
        if (!crosses) { pieces.push_back({k, bit_run(t), high}); continue; }
        // A bit run imod(idiv(z, 2^lo), 2^count) crossing a field boundary is split there.
        const auto &r = arena.nodes[t];
        const auto count = r.op == "imod" && r.args.size() == 1 && r.data.size() == 1 ? PackedDecodePass::power_of_two(r.data[0])
                                                                                         : std::optional<unsigned>{};
        if (!count) return false;
        Id z = r.args[0];
        unsigned lo = 0;
        const auto &q = arena.nodes[z];
        if (q.op == "idiv" && q.args.size() == 1 && q.data.size() == 1)
          if (auto shifted = PackedDecodePass::power_of_two(q.data[0])) { lo = *shifted; z = q.args[0]; }
        if (!arena.known_bits(z).integer || !arena.nodes[z].bounds || arena.nodes[z].bounds->first < 0) return false;
        run(z, lo, *count, k);
      }
      return true;
    };
    Z mask = 0;
    if (!collect(x, 0, mask, false)) return std::nullopt;
  }
  if (c0 < 0 || c0 >= pow2(w)) return std::nullopt;
  // Field sums: constant parts of c0, then each piece (all inside one field).
  Z fraction_high = c0 & (pow2(f) - 1), exponent_low = (c0 >> f) & (pow2(e) - 1), exponent_high = exponent_low;
  Z sign_high = c0 >> (w - 1);
  std::vector<Id> fraction{arena.constant(Q(c0 & (pow2(f) - 1)))}, exponent{arena.constant(Q(exponent_low))},
      sign{arena.constant(Q(sign_high))};
  for (const auto &p : pieces) {
    const unsigned bits = unsigned(boost::multiprecision::msb(p.high)) + 1;
    if (p.k + bits <= f) {
      fraction_high += p.high << p.k;
      fraction.push_back(arena.mul({arena.constant(Q(pow2(p.k))), p.t}));
    } else if (p.k >= f && p.k + bits <= w - 1) {
      exponent_high += p.high << (p.k - f);
      exponent.push_back(arena.mul({arena.constant(Q(pow2(p.k - f))), p.t}));
      const auto &b = arena.nodes[p.t].bounds;
      if (b && b->first > 0) exponent_low += floorq(b->first) << (p.k - f);
    } else if (p.k == w - 1 && bits == 1) {
      sign_high += p.high;
      sign.push_back(p.t);
    } else return std::nullopt;
  }
  if (fraction_high >= pow2(f) || exponent_high > pow2(e) - 2 || sign_high > 1) return std::nullopt;
  const Id F = arena.add(fraction), E = arena.add(exponent), S = arena.add(sign);
  // The magnitude, then the sign as a selection on S = 1 (the spelling of the references' decoders,
  // where(s == 1, -m, m)); a constant sign is a constant factor.
  Id magnitude = arena.mul({arena.exp2(arena.sub(E, arena.constant(Q(bias)))), arena.add({arena.one, arena.mul({arena.constant(Q(1) / Q(pow2(f))), F})})});
  if (exponent_low < 1)
    magnitude = arena.select(arena.compare("eq", E, arena.zero), arena.mul({arena.constant(Q(1) / Q(pow2(bias + f - 1))), F}), magnitude);
  ++arena.stats["bit_field_float_bitcasts"];
  if (const auto v = arena.value(S)) return *v == 0 ? magnitude : arena.neg(magnitude);
  return arena.select(arena.compare("eq", S, arena.one), arena.neg(magnitude), magnitude);
}

// R when x is R xor 2^(w-1) in the importer's form R + 2^(w-1) - 2^w floor(R / 2^(w-1)) (three terms,
// any order) with R a known integer bounded in [0, 2^w); else none. O(terms).
inline auto Importer::sign_flipped_word(Id x, unsigned w) -> std::optional<Id> {
  if (w < 2 || arena.nodes[x].op != "add") return std::nullopt;
  const auto parts = arena.terms(x);
  if (parts.size() != 3) return std::nullopt;
  const Q top = Q(pow2(w - 1));
  bool constant = false;
  Id word = invalid, quotient = invalid;
  for (const auto &[t, c] : parts) {
    if (t == arena.one && c == top) constant = true;
    else if (c == 1 && word == invalid) word = t;
    else if (c == -Q(pow2(w)) && quotient == invalid) quotient = t;
    else return std::nullopt;
  }
  if (!constant || word == invalid || quotient == invalid) return std::nullopt;
  const auto &q = arena.nodes[quotient];
  if (q.op != "idiv" || q.args.size() != 1 || q.args[0] != word || q.data.size() != 1 || q.data[0] != top)
    return std::nullopt;
  const auto &b = arena.nodes[word].bounds;
  if (!b || b->first < 0 || b->second >= Q(pow2(w)) || !arena.known_bits(word).integer) return std::nullopt;
  return word;
}

// f16, bf16 or f32 bits whose bounds fix the sign and a normal exponent field (e.g. the uint4
// dequantization idiom (w & 0x000F000F) | 0x64006400) are affine in the fraction bits:
// +-2^(e-bias-f) (bits - header*2^f + 2^f). O(1).
inline auto Importer::fixed_header_float(Id x, unsigned w, const std::string &dst) -> std::optional<Id> {
  unsigned fraction = 0, exponent_bits = 0;
  if (dst == "f16" && w == 16) { fraction = 10; exponent_bits = 5; }
  else if (dst == "bf16" && w == 16) { fraction = 7; exponent_bits = 8; }
  else if (dst == "f32" && w == 32) { fraction = 23; exponent_bits = 8; }
  else return std::nullopt;
  const auto &bound = arena.nodes[x].bounds;
  const Q unit = Q(pow2(fraction));
  if (!bound || bound->first < 0 || bound->second >= Q(pow2(w)) ||
      floorq(bound->first / unit) != floorq(bound->second / unit)) return std::nullopt;
  const Z header = floorq(bound->first / unit);
  const Z exponent = modz(header, pow2(exponent_bits));
  if (exponent == 0 || exponent == pow2(exponent_bits) - 1) return std::nullopt;
  const int bias = (1 << (exponent_bits - 1)) - 1;
  const int shift = exponent.convert_to<int>() - bias - int(fraction);
  const Q scale = shift >= 0 ? Q(pow2(unsigned(shift))) : Q(1, pow2(unsigned(-shift)));
  Id significand = arena.add({x, arena.constant(unit - Q(header) * unit)});
  return arena.mul({arena.constant(header >= pow2(exponent_bits) ? -scale : scale), significand});
}

// Rule (encoding range): the bits of an f16, bf16 or f32 value x whose storage range
// (Arena::storage_range) is [lo, hi] with 0 < lo, or with 0 = lo for a value whose sign bit is clear
// (sign_clear). Every hardware rounding of a value in [lo, hi] lies in [RD(lo), RU(hi)], and the
// encoding of nonnegative values (+0.0 first) is monotone, so the bits lie in
// [(floor(log2 lo) + bias) 2^f, (floor(log2 hi) + bias + 1) 2^f] for lo at least the smallest
// normal (else from 0), capped at the largest finite encoding when hi <= MAX (else at the infinity
// encoding). Any other x keeps [0, 2^w - 1]. O(one storage_range query + digits).
inline auto Importer::encoding_bounds(Id x, const std::string &src, unsigned w) -> Bounds {
  const auto all = Bounds(std::pair(Q(0), Q(pow2(w) - 1)));
  unsigned fraction = 0, bias = 0;
  if (src == "f32" && w == 32) { fraction = 23; bias = 127; }
  else if (src == "f16" && w == 16) { fraction = 10; bias = 15; }
  else if (src == "bf16" && w == 16) { fraction = 7; bias = 127; }
  else return all;
  const auto [lo, hi] = arena.storage_range(x);
  // A zero lower end is kept only for a value whose sign bit is known clear (sign_clear): its zero is +0.0,
  // encoded as 0, the lowest encoding of a nonnegative value; another zero may be -0.0 (sign bit set).
  if (!lo || *lo < 0 || (*lo == 0 && !sign_clear(x))) return all;
  // floor(log2 q) of a positive rational. O(digits).
  const auto exponent = [](const Q &q) {
    long e = long(boost::multiprecision::msb(q.numerator())) - long(boost::multiprecision::msb(q.denominator()));
    const auto power = [](long k) { return k >= 0 ? Q(pow2(unsigned(k))) : Q(1, pow2(unsigned(-k))); };
    while (power(e) > q) --e;
    while (power(e + 1) <= q) ++e;
    return e;
  };
  const Z unit = pow2(fraction);
  const long min_normal = 1 - long(bias);
  Q lower = 0;
  if (*lo > 0 && exponent(*lo) >= min_normal) lower = Q(Z(exponent(*lo) + long(bias)) * unit);
  const Z largest = Z(2 * bias) * unit + unit - 1, infinity = Z(2 * bias + 1) * unit;
  const Q max_finite = Q(pow2(bias + 1) - pow2(bias - fraction));
  Q upper = Q(infinity);
  if (hi && *hi <= max_finite) {
    const Z e = Z(exponent(*hi) + long(bias) + 1) * unit;
    upper = Q(e < largest ? e : largest);
  }
  if (lower > upper) return all;
  ++arena.stats["floating_encoding_ranges"];
  return std::pair(lower, upper);
}

// Whether the floating value x has a clear sign bit in every hardware evaluation that the real value
// models (IEEE 754): an absolute value (abs clears the sign bit, also of a zero); a maximum, or a Max fold
// with count > 0, of such values and -inf (the result is one of the finite operands); a product of such
// values with a positive coefficient (the sign of a product is the exclusive or of the operand signs, zeros
// included); or a positive constant. Sufficient, not complete. At most 16 levels. O(nodes visited).
inline auto Importer::sign_clear(Id x, unsigned depth) -> bool {
  const auto &n = arena.nodes[x];
  if (const auto v = arena.value(x)) return *v > 0;
  if (auto it = sign_clear_memo.find(x); it != sign_clear_memo.end()) return it->second;
  if (depth >= 16) return false;
  if (n.op == "abs") return true;
  bool result = false;
  const auto all_clear = [&](const std::vector<Id> &args, bool skip_neginf) {
    bool any = false;
    for (Id y : args) {
      if (skip_neginf && arena.neginf(y)) continue;
      if (!sign_clear(y, depth + 1)) return false;
      any = true;
    }
    return any;
  };
  const auto args = n.args; // copied: the queries below may intern nodes
  if (n.op == "max") result = all_clear(args, true);
  else if (n.op == "fold" && n.tag == "Max" && args.size() == 2 && n.data.size() == 2 && n.data[1] > 0)
    result = all_clear(args, true);
  else if (n.op == "mul" && n.data.size() == 1 && n.data[0] > 0 && !args.empty()) result = all_clear(args, false);
  if (result) sign_clear_memo.emplace(x, true);
  return result;
}

// An integer word read as f32, f16 or bf16 whose fraction field is zero and whose biased exponent field is
// proved inside the normal range [1, 2^E - 2] is exactly 2^(field - bias): the exponent built by integer
// arithmetic, e.g. (e + 127) << 23. The word's bits are its residue modulo 2^width (a signed source is the
// two's-complement reading of its word). Fraction and field come from the arena's exact residue and quotient
// and their interval bounds. With `refuse`, a zero fraction whose field is not proved normal (zero,
// subnormal, infinity, NaN or a negative sign) is refused precisely; otherwise none is returned and the
// other bitcast rules apply. O(affine terms of the word).
inline auto Importer::exponent_field_power(Id x, const std::string &src, const std::string &dst, bool refuse) -> std::optional<Id> {
  const unsigned w = width(src);
  unsigned fraction_bits = 0, bias = 0;
  if (dst == "f32" && w == 32) { fraction_bits = 23; bias = 127; }
  else if (dst == "f16" && w == 16) { fraction_bits = 10; bias = 15; }
  else if (dst == "bf16" && w == 16) { fraction_bits = 7; bias = 127; }
  else return std::nullopt;
  if (!arena.known_bits(x).integer) return std::nullopt;
  const auto &n = arena.nodes[x];
  Id word = n.op == "signed" && n.args.size() == 1 && n.data.size() == 1 && n.data[0] == Q(w) ? n.args[0] : x;
  Id bits = arena.imod(word, pow2(w));
  // The fraction is zero when the arena's residue is, or when the word's known bits clear the fraction
  // field (e.g. 2^23 q + select(c, 0, 2^23), a rounded-up exponent field). Only in the last-resort
  // use (`refuse`), not in the early bf16 use or the rules between. Exact. O(known bits).
  if (arena.imod(bits, pow2(fraction_bits)) != arena.zero) {
    if (!refuse) return std::nullopt;
    const auto known = arena.known_bits(word);
    const Z low = pow2(fraction_bits) - 1;
    if (!known.integer || (known.zero & low) != low) return std::nullopt;
    ++arena.stats["exponent_field_known_zero_fractions"];
  }
  Id field = arena.idiv(bits, pow2(fraction_bits));
  const Z top = pow2(w - 1 - fraction_bits) - 2;
  const auto &range = arena.nodes[field].bounds;
  // A zero exponent field with a zero fraction (and sign) is +0.0 (IEEE 754): a field that may be
  // 0 gives select(field == 0, 0, 2^(field - bias)), exact for every field in [0, top]. Only the
  // last-resort (refusing) use takes it; the early bf16 use keeps the normal range.
  if (!range || range->first < Q(refuse ? 0 : 1) || range->second > Q(top)) {
    if (!refuse) return std::nullopt;
    throw Unsupported("integer-built " + dst + " exponent field is not proved in the range [0," +
                      top.str() + "]" + (range ? " (bounds " + str(range->first) + ".." + str(range->second) + ")" : ""),
                      "expression_form_unsupported", {{"word_expression", arena.render(word, 6)}});
  }
  ++arena.stats["exponent_field_powers"];
  const Id power = arena.exp2(arena.sub(field, arena.constant(Q(bias))));
  if (range->first >= Q(1)) return power;
  ++arena.stats["exponent_field_zero_cases"];
  return arena.select(arena.compare("eq", field, arena.zero), arena.zero, power);
}

inline auto Importer::literal(const std::string &s, const std::string &t) -> Id {
  if (s == "-inf" || s == "-infinity" || s == "-Infinity")
    return arena.infinity(-1);
  if (s == "inf" || s == "+inf" || s == "infinity" || s == "Infinity")
    return arena.infinity(1);
  if (t == "pred" && (s == "true" || s == "false"))
    return s == "true" ? arena.one : arena.zero;
  try {
    Q q;
    // A binary32/binary64 literal denotes its nearest IEEE value (as a host float literal does),
    // not the decimal number spelled. floatFromChars rounds once, directly to the literal's type,
    // and accepts an exact subnormal; only overflow and underflow to zero are out of range. O(digits).
    const auto binary = [&](auto parsed, unsigned fraction) {
      decltype(parsed) f = 0;
      const auto r = sentryward::equivalence::floatFromChars(s.data(), s.data() + s.size(), f);
      if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || !std::isfinite(f))
        throw Unsupported("constant " + s + " type " + t);
      using Word = std::conditional_t<sizeof(f) == 4, uint32_t, uint64_t>;
      return ieee_value(std::bit_cast<Word>(f), 8 * sizeof(f), fraction);
    };
    if (t == "f32") q = binary(float{}, 23);
    else if (t == "f64") q = binary(double{}, 52);
    else if (s.starts_with("0x") || s.starts_with("0X"))
      q = Q(Z(s));
    else
      q = decimal(s);
    // PTX reads an integer constant used as a predicate as C does: zero is false, nonzero true
    // (ISA, Predicate Constants), so `mov.pred %p, -1` is true, not the number -1.
    if (t == "pred")
      return q == 0 ? arena.zero : arena.one;
    if (!floating(t)) {
      Z v = modz(q.numerator() / q.denominator(), pow2(width(t)));
      if (t.starts_with("s") && v >= pow2(width(t) - 1))
        v -= pow2(width(t));
      q = Q(v);
    }
    return arena.constant(q);
  } catch (const Unsupported &) {
    throw;
  } catch (...) {
    throw Unsupported("constant " + s + " type " + t);
  }
}

// Whether the binary encoding of V in `format` (f16, bf16, f32 or f64) has its k low fraction bits zero, for
// every value V may take: V is a typed real read of a format S (interpretation real:S or real:byte-address:S) with at
// most p - k significant bits, an exponent range inside the format's and a smallest subnormal spacing at least
// 2^k times the format's (then V = m 2^z with |m| < 2^(p-k) and z at or above the format's spacing exponent + k,
// and its encoding, normal or subnormal, is a multiple of 2^k); a constant representable with p - k bits at
// that spacing; the negation of such a value (the sign bit is not a fraction bit); or a Select of two such
// values. Anything else: false. O(depth) nodes, depth at most 8.
inline auto Importer::zero_low_fraction_bits(Id v, const std::string &format, unsigned k, unsigned depth) -> bool {
  const auto target = float_format(format);
  if (!target || k == 0 || k >= target->precision || depth > 8) return false;
  const FloatFormat reduced{target->precision - k, target->max_exponent, target->min_normal_shift};
  if (const auto q = arena.value(v)) return representable(*q, reduced);
  const auto &n = arena.nodes[v];
  if (n.op == "read") {
    // Arena::read tags are "<allocation>\n<interpretation>".
    const auto newline = n.tag.rfind('\n');
    const std::string interpretation = newline == std::string::npos ? n.tag : n.tag.substr(newline + 1);
    const auto colon = interpretation.rfind(':');
    if (!interpretation.starts_with("real:") || colon == std::string::npos) return false;
    const auto source = float_format(interpretation.substr(colon + 1));
    if (!source) return false;
    const long source_spacing = 1 - long(source->min_normal_shift) - long(source->precision);
    const long target_spacing = 1 - long(target->min_normal_shift) - long(target->precision);
    return source->precision <= reduced.precision && source->max_exponent <= target->max_exponent &&
           source_spacing >= target_spacing + long(k);
  }
  if (n.op == "mul" && n.args.size() == 1 && n.data.size() == 1 && (n.data[0] == Q(1) || n.data[0] == Q(-1)))
    return zero_low_fraction_bits(n.args[0], format, k, depth + 1);
  if (n.op == "select" && n.args.size() == 3)
    return zero_low_fraction_bits(n.args[1], format, k, depth + 1) &&
           zero_low_fraction_bits(n.args[2], format, k, depth + 1);
  return false;
}

// The rule at its use in cast: x = 2^k * (floor((floatbits_w(V) + c) / 2^k) mod M) (the residue may be absent),
// 0 <= c < 2^k, 2^k M >= 2^w, floatbits of the w-bit format dst, and zero_low_fraction_bits(V, dst, k). Then
// floatbits_w(V) = 2^k q with 0 <= q < 2^(w-k), floor((2^k q + c) / 2^k) = q, q mod M = q and x = floatbits_w(V):
// read as dst, x is V. Returns V, or none. O(1) plus zero_low_fraction_bits.
inline auto Importer::rounded_low_fraction_identity(Id x, const std::string &dst, unsigned w) -> std::optional<Id> {
  const auto power_exponent = [](const Q &q) -> std::optional<unsigned> {
    if (q.denominator() != 1 || q <= 0) return std::nullopt;
    const Z z = q.numerator();
    if ((z & (z - 1)) != 0) return std::nullopt;
    return unsigned(boost::multiprecision::msb(z));
  };
  const auto &scaled = arena.nodes[x];
  if (scaled.op != "mul" || scaled.args.size() != 1 || scaled.data.size() != 1) return std::nullopt;
  const auto k = power_exponent(scaled.data[0]);
  if (!k || *k == 0 || *k >= w) return std::nullopt;
  Id quotient = scaled.args[0];
  if (const auto &r = arena.nodes[quotient]; r.op == "imod") {
    if (r.args.size() != 1 || r.data.size() != 1) return std::nullopt;
    const auto m = power_exponent(r.data[0]);
    if (!m || *m + *k < w) return std::nullopt;
    quotient = r.args[0];
  }
  const auto &d = arena.nodes[quotient];
  if (d.op != "idiv" || d.args.size() != 1 || d.data.size() != 1 || d.data[0] != Q(pow2(*k))) return std::nullopt;
  const auto &sum = arena.nodes[d.args[0]];
  if (sum.op != "add" || sum.args.size() != 2 || sum.data.size() != 2) return std::nullopt;
  Id bits = invalid; Q offset = -1;
  for (unsigned j = 0; j < 2; ++j)
    if (sum.args[j] == arena.one && arena.nodes[sum.args[1 - j]].op == "floatbits" && sum.data[1 - j] == Q(1)) {
      offset = sum.data[j]; bits = sum.args[1 - j];
    }
  if (bits == invalid || offset < 0 || offset >= Q(pow2(*k))) return std::nullopt;
  const auto &f = arena.nodes[bits];
  if (f.tag != dst || f.args.size() != 1 || f.data.size() != 1 || f.data[0] != Q(w)) return std::nullopt;
  if (!zero_low_fraction_bits(f.args[0], dst, *k)) return std::nullopt;
  ++arena.stats["rounded_low_fraction_identities"];
  return f.args[0];
}

} // namespace rg
