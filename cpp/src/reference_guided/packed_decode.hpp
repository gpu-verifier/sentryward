#pragma once
#include "core.hpp"
namespace rg {
// A local, exact finite-domain proof. The pass never expands an array, follows
// an address producer, or assumes a numeric range for an unknown storage read.
// Only one contiguous four-bit slice may influence a candidate decoder.
struct PackedDecodePass {
  struct Bits {
    std::string allocation;
    Id address = invalid; // canonical bit address, not a byte address
    unsigned count = 0;
  };
  using Resolve = std::function<std::optional<Bits>(Id, unsigned, unsigned)>;
  struct Slice {
    Id source = invalid;
    unsigned lo = 0, count = 0;
    std::optional<Bits> canonical;
  };
  struct Instruction {
    Id source;
    std::vector<unsigned> args;
    std::optional<Bits> bits;
    unsigned bit_shift = 0;
  };
  // Affine4: scale * field + offset on all sixteen field values (e.g. offset-binary uint4, field - 8).
  enum Decoder { Unknown, Signed4, FP4, Affine4 };
  // A program signature's truth-table verdict; scale and offset define an Affine4 decode.
  struct Pattern { Decoder decoder; Q scale, offset; };
  Arena &arena;
  // The pass's decoder kind; admits() gives the decoders it may introduce.
  // Keep the target immutable because normalized results are cached by DAG ID.
  const Decoder target;
  // Signed4 also admits Affine4 (an exact affine field decode, e.g. offset-binary uint4); FP4 admits
  // only FP4; Unknown admits every kind.
  bool admits(Decoder d) const { return target==Unknown || d==target || (target==Signed4 && d==Affine4); }
  std::unordered_map<Id, std::optional<Slice>> slices;
  std::unordered_map<Id, Id> normalized;
  std::unordered_set<Id> known_integers;
  std::map<std::tuple<Id,unsigned,unsigned>,std::optional<Bits>> resolved;
  std::unordered_map<std::string, Pattern> patterns;
  static constexpr unsigned max_nodes = 32, max_depth = 24;
  // float_field_decode only: its programs may use the word-level bit operators (bit_word_op) and are
  // larger (node_limit nodes, sums of up to arg_limit terms); every other entry keeps the limits above.
  bool bit_words = false;
  unsigned node_limit = max_nodes, arg_limit = 8;
  // float_field_decode results per (root, format) and its truth tables per program signature (the decoded
  // field offset within the window, or none).
  std::map<std::pair<Id,std::string>,std::optional<Id>> float_fields;
  std::unordered_map<std::string,std::optional<std::pair<unsigned,std::vector<Q>>>> float_tables;
  explicit PackedDecodePass(Arena &arena, Decoder kind = Unknown) : arena(arena), target(kind) {}

  static std::optional<unsigned> power_of_two(const Q &q) {
    if(q.denominator()!=1 || q<=0 || q>Q(pow2(256)))return {};
    Z z=q.numerator();
    if((z & (z-1))!=0)return {};
    return boost::multiprecision::msb(z);
  }
  std::optional<Bits> resolve(const Slice &s,const Resolve &mapper) {
    if(s.canonical)return s.canonical;
    auto key=std::tuple(s.source,s.lo,s.count);
    if(auto it=resolved.find(key);it!=resolved.end())return it->second;
    auto value=mapper(s.source,s.lo,s.count);
    resolved.emplace(key,value);
    return value;
  }
  bool integer_impl(Id id,unsigned &budget,unsigned depth=0) const {
    if(depth>8 || budget==0)return false;
    --budget;
    if(known_integers.contains(id))return true;
    const auto &n=arena.nodes[id];
    if(n.op=="const")return n.data[0].denominator()==1;
    // floatbits is the integer storage encoding, not the floating value.
    // Its integral nature must survive exact pack/unpack arithmetic.
    if(n.op=="readbits" || n.op=="extractbits" || n.op=="packedbits" || n.op=="floatbits" || n.op=="idiv" || n.op=="word" || n.op=="signed" || n.op=="word_shr" || n.op=="word_shl" || n.op=="word_or")return true;
    if(n.op=="imod")return integer_impl(n.args[0],budget,depth+1) && n.data[0].denominator()==1;
    if((n.op=="add" || n.op=="mul") && n.args.size()<=4) {
      for(const auto &q:n.data)if(q.denominator()!=1)return false;
      for(Id arg:n.args)if(!integer_impl(arg,budget,depth+1))return false;
      return true;
    }
    return false;
  }
  bool integer(Id id) const {
    unsigned budget=max_nodes;
    return integer_impl(id,budget);
  }
  // A demanded packed slice can discard a proved low radix digit:
  // floor((s*y+r)/(s*d)) = floor(y/d), for integer y and 0 <= r < s.
  // Keep this local to packed transport; do not add another search to general
  // arithmetic construction. At most eight addends and eight power-of-two
  // radices are considered, sharing the transport visit budget.
  std::optional<Id> mixed_radix_quotient(Id dividend, const Z &divisor,
                                        unsigned &budget) {
    const auto &n = arena.nodes[dividend];
    if (n.op != "add" || n.args.size() > 8 || n.args.size() != n.data.size() ||
        !n.facts.finite || !power_of_two(Q(divisor))) return {};
    std::set<Z> radices;
    for (const auto &coefficient : n.data) {
      if (coefficient.denominator() != 1 || !small(coefficient)) return {};
      Z radix = boost::multiprecision::gcd(
          divisor, Z(boost::multiprecision::abs(coefficient.numerator())));
      if (radix > 1) radices.insert(std::move(radix));
    }
    for (const Z &radix : radices) {
      if (budget == 0) return {};
      --budget;
      ++arena.stats["packed_radix_probes"];
      Q low(0), high(0);
      bool valid = true, has_quotient = false;
      for (size_t j = 0; j < n.args.size(); ++j) {
        if (budget == 0) return {};
        --budget;
        Z quotient = floorz(n.data[j].numerator(), radix);
        Z remainder = modz(n.data[j].numerator(), radix);
        if (quotient != 0) {
          has_quotient = true;
          if (!integer_impl(n.args[j], budget)) { valid = false; break; }
        }
        if (remainder != 0) {
          const auto &term = arena.nodes[n.args[j]];
          if (!term.facts.finite || !term.bounds) { valid = false; break; }
          low += Q(remainder) * term.bounds->first;
          high += Q(remainder) * term.bounds->second;
        }
      }
      if (!valid || !has_quotient || low < 0 || high >= Q(radix)) continue;
      std::vector<Id> high_terms;
      for (size_t j = 0; j < n.args.size(); ++j) {
        Z quotient = floorz(n.data[j].numerator(), radix);
        if (quotient != 0)
          high_terms.push_back(arena.mul({arena.constant(Q(quotient)), n.args[j]}));
      }
      ++arena.stats["packed_radix_rewrites"];
      return arena.idiv(arena.add(std::move(high_terms)), divisor / radix);
    }
    return {};
  }
  // Preserve the dependence between an index's parity and its chosen nibble.
  // This is a two-point Boolean identity, not an assumption about the index.
  Id select_address(Id predicate,Id yes,Id no) {
    const auto &p=arena.nodes[predicate];
    if(p.op=="compare" && (p.tag=="eq" || p.tag=="ne")) {
      for(unsigned i=0;i<2;++i) {
        auto constant=arena.value(p.args[i]);
        Id bit=p.args[1-i];const auto &b=arena.nodes[bit].bounds;
        if(!constant || (*constant!=0 && *constant!=1) || !b || b->first<0 || b->second>1)continue;
        // Only proved integer values are accepted, not a real interval [0,1].
        if(!integer(bit))continue;
        bool at_zero=(*constant==0)==(p.tag=="eq");
        auto delta=arena.value(arena.sub(yes,no));
        if(!delta)continue;
        return at_zero?arena.add({yes,arena.mul({arena.constant(-*delta),bit})})
                      :arena.add({no,arena.mul({arena.constant(*delta),bit})});
      }
    }
    return arena.select(predicate,yes,no);
  }
  std::optional<Slice> transport_impl(Id id,const Resolve &mapper,unsigned &budget,unsigned depth=0) {
    if(depth>max_depth || budget==0)return {};
    --budget;
    ++arena.stats["packed_transport_visits"];
    if(auto it=slices.find(id);it!=slices.end())return it->second;
    const auto &n=arena.nodes[id];std::optional<Slice> result;
    if(n.op=="readbits" && n.args.size()==1 && n.data.size()==1 &&
       n.data[0].denominator()==1 && n.data[0]>0 && n.data[0]<=256) {
      result=Slice{id,0,n.data[0].numerator().convert_to<unsigned>(),{}};
    } else if(n.op=="packedbits" && n.args.size()==1 && n.data.size()==1 && n.data[0]==4) {
      result=Slice{invalid,0,4,Bits{n.tag,n.args[0],4}};
    } else if(n.args.size()==1 && (n.op=="extractbits" || n.op=="idiv" || n.op=="imod" || n.op=="word")) {
      unsigned lo=0,count=256;
      bool valid=true;
      if(n.op=="extractbits") {
        valid=n.data.size()==2 && n.data[0].denominator()==1 && n.data[1].denominator()==1 &&
              n.data[0]>=0 && n.data[0]<=256 && n.data[1]>0 && n.data[1]<=256;
        if(valid) {lo=n.data[0].numerator().convert_to<unsigned>();count=n.data[1].numerator().convert_to<unsigned>();}
      } else if(n.op=="word") {
        valid=n.data.size()==1 && n.data[0].denominator()==1 && n.data[0]>0 && n.data[0]<=256;
        if(valid)count=n.data[0].numerator().convert_to<unsigned>();
      } else {
        auto shift=n.data.size()==1?power_of_two(n.data[0]):std::optional<unsigned>{};
        valid=shift.has_value();
        if(valid) {if(n.op=="idiv")lo=*shift;else count=*shift;}
      }
      if(valid)if(auto p=transport_impl(n.args[0],mapper,budget,depth+1);p && lo<p->count) {
        if(n.op!="extractbits" || lo+count<=p->count) {
          count=std::min(count,p->count-lo);
          if(count) {
            if(p->canonical) {
              auto b=*p->canonical;b.address=arena.add({b.address,arena.constant(lo)});b.count=count;
              result=Slice{invalid,0,count,b};
            } else result=Slice{p->source,p->lo+lo,count,{}};
          }
        }
      }
      if (!result && valid && n.op == "idiv")
        if (auto reduced = mixed_radix_quotient(n.args[0], n.data[0].numerator(), budget))
          result = transport_impl(*reduced, mapper, budget, depth+1);
    } else if(n.op=="select" && n.args.size()==3) {
      auto yes=transport_impl(n.args[1],mapper,budget,depth+1),no=transport_impl(n.args[2],mapper,budget,depth+1);
      if(yes && no && yes->count==no->count && yes->count<=4) {
        auto y=resolve(*yes,mapper),z=resolve(*no,mapper);
        if(y && z && y->allocation==z->allocation)
          result=Slice{invalid,0,y->count,Bits{y->allocation,select_address(n.args[0],y->address,z->address),y->count}};
      }
    }
    slices.emplace(id,result);
    return result;
  }
  std::optional<Slice> transport(Id id,const Resolve &mapper) {
    unsigned budget=max_nodes;
    return transport_impl(id,mapper,budget);
  }
  static bool small(const Q &q) {
    Z numerator=q.numerator();if(numerator<0)numerator=-numerator;
    return (numerator==0 || boost::multiprecision::msb(numerator)<512) &&
           boost::multiprecision::msb(q.denominator())<512;
  }
  static bool allowed(const Node &n) {
    if(n.args.size()>8)return false;
    for(const auto &q:n.data)if(!small(q))return false;
    if(n.op=="const" || n.op=="add" || n.op=="mul")return true;
    if((n.op=="idiv" || n.op=="imod" || n.op=="word" || n.op=="signed" || n.op=="exp2") && n.args.size()==1)return true;
    if((n.op=="xor" || n.op=="compare" || n.op=="word_or") && n.args.size()==2)return true;
    return n.op=="select" && n.args.size()==3;
  }
  // The word-level bit operators of float_field_decode's programs (bit_words): bit slices, constant
  // masks and shifts of integer words, and sums or products of up to arg_limit terms.
  bool bit_word_op(const Node &n) const {
    if(n.args.size()>arg_limit)return false;
    for(const auto &q:n.data)if(!small(q))return false;
    if(n.op=="add" || n.op=="mul")return true;
    if((n.op=="extractbits" || n.op=="constant_bit_mask") && n.args.size()==1 && n.data.size()==2)return true;
    return (n.op=="word_shr" && n.args.size()==2 && n.data.size()==2) || (n.op=="word_shl" && n.args.size()==2 && n.data.size()==1);
  }
  std::optional<unsigned> program(Id id,const Resolve &mapper,std::vector<Instruction> &out,
                                  std::unordered_map<Id,unsigned> &memo,unsigned depth=0) {
    if(depth>max_depth)return {};
    if(auto it=memo.find(id);it!=memo.end())return it->second;
    if(out.size()>=node_limit)return {};
    Instruction step{id,{},{}};
    if(auto s=transport(id,mapper);s && s->count<=4)step.bits=resolve(*s,mapper);
    if(!step.bits) {
      const auto &n=arena.nodes[id];
      if(!allowed(n) && !(bit_words && bit_word_op(n)))return {};
      for(Id arg:n.args) {
        auto slot=program(arg,mapper,out,memo,depth+1);
        if(!slot)return {};
        step.args.push_back(*slot);
      }
    }
    if(out.size()>=node_limit)return {};
    unsigned slot=unsigned(out.size());out.push_back(std::move(step));memo.emplace(id,slot);return slot;
  }
  std::optional<Q> evaluate(const Instruction &step,const std::vector<Q> &values,unsigned input) {
    if(step.bits)return Q((input>>step.bit_shift)&((1u<<step.bits->count)-1));
    const auto &n=arena.nodes[step.source];
    auto arg=[&](unsigned j)->const Q& {return values.at(step.args.at(j));};
    if(n.op=="const")return n.data[0];
    if(n.op=="add") {Q r=0;for(unsigned j=0;j<step.args.size();++j) {r+=n.data[j]*arg(j);if(!small(r))return {};}return r;}
    if(n.op=="mul") {Q r=n.data[0];for(unsigned j=0;j<step.args.size();++j) {r*=arg(j);if(!small(r))return {};}return r;}
    if(n.op=="idiv" || n.op=="imod") {
      if(n.data.size()!=1 || n.data[0]<=0)return {};
      Q quotient(floorq(arg(0)/n.data[0]));return n.op=="idiv"?quotient:arg(0)-quotient*n.data[0];
    }
    if(n.op=="word" || n.op=="signed") {
      if(arg(0).denominator()!=1 || n.data[0].denominator()!=1 || n.data[0]<=0 || n.data[0]>256)return {};
      unsigned width=n.data[0].numerator().convert_to<unsigned>();Z z=modz(arg(0).numerator(),pow2(width));
      if(n.op=="signed" && z>=pow2(width-1))z-=pow2(width);
      return Q(z);
    }
    if(n.op=="xor") {
      if(arg(0).denominator()!=1 || arg(1).denominator()!=1 || arg(0)<0 || arg(1)<0)return {};
      return Q(Z(arg(0).numerator()^arg(1).numerator()));
    }
    if(n.op=="word_or") {
      if(arg(0).denominator()!=1 || arg(1).denominator()!=1 || n.data.size()!=1 ||
         n.data[0]<1 || n.data[0]>256 || n.data[0].denominator()!=1)return {};
      Z modulus=pow2(n.data[0].numerator().convert_to<unsigned>());
      return Q(Z(modz(arg(0).numerator(),modulus)|modz(arg(1).numerator(),modulus)));
    }
    if(n.op=="compare") {
      bool b;
      if(n.tag=="eq")b=arg(0)==arg(1);else if(n.tag=="ne")b=arg(0)!=arg(1);
      else if(n.tag=="lt")b=arg(0)<arg(1);else if(n.tag=="le")b=arg(0)<=arg(1);
      else if(n.tag=="gt")b=arg(0)>arg(1);else if(n.tag=="ge")b=arg(0)>=arg(1);else return {};
      return Q(b);
    }
    if(n.op=="select")return arg(0)!=0?arg(1):arg(2);
    if(n.op=="exp2") {
      if(arg(0).denominator()!=1 || arg(0)<-256 || arg(0)>256)return {};
      int e=arg(0).numerator().convert_to<int>();return e>=0?Q(pow2(unsigned(e))):Q(1,pow2(unsigned(-e)));
    }
    // Word-level bit operators (bit_words programs only), as the Arena defines them: extractbits(z; lo, c)
    // is bits [lo, lo + c) of z, constant_bit_mask(z; m, w) is (z mod 2^w) & m, word_shr(z, s; w, sign) is
    // floor(z / 2^min(s, w)) (the count clamped at the width), word_shl(z, s; w) is z 2^s mod 2^w for s < w
    // and 0 for s >= w. Integer operands only.
    const auto natural=[&](const Q &q,unsigned limit) -> std::optional<unsigned> {
      if(q.denominator()!=1 || q<0 || q>Q(limit))return {};
      return q.numerator().convert_to<unsigned>();
    };
    if(n.op=="extractbits" || n.op=="constant_bit_mask") {
      if(arg(0).denominator()!=1)return {};
      if(n.op=="extractbits") {
        const auto lo=natural(n.data[0],256),count=natural(n.data[1],256);
        if(!lo || !count)return {};
        return Q(modz(floorz(arg(0).numerator(),pow2(*lo)),pow2(*count)));
      }
      const auto w=natural(n.data[1],256);
      if(!w || n.data[0].denominator()!=1 || n.data[0]<0)return {};
      return Q(Z(modz(arg(0).numerator(),pow2(*w)) & n.data[0].numerator()));
    }
    if(n.op=="word_shr" || n.op=="word_shl") {
      const auto w=natural(n.data[0],256);
      if(!w || *w==0 || arg(0).denominator()!=1 || arg(1).denominator()!=1 || arg(1)<0)return {};
      const unsigned s=arg(1)>=Q(*w)?*w:arg(1).numerator().convert_to<unsigned>();
      if(n.op=="word_shr")return Q(floorz(arg(0).numerator(),pow2(s)));
      return s>=*w?Q(0):Q(modz(arg(0).numerator()*pow2(s),pow2(*w)));
    }
    return {};
  }
  // Rule (float field decode): w-bit integer bits B read as an IEEE-style binary format (f fraction bits,
  // e exponent bits, bias) whose program (bit_words: arithmetic, selections, bit slices, masks and shifts,
  // at most node_limit nodes) reads storage only through slices of at most four bits of one allocation
  // within a window of at most eight consecutive storage bits (e.g. an FP4 code turned into bf16 bits by
  // byte-permute lookups of constant tables). B is evaluated exactly on all 2^span window values: when it
  // depends only on one four-bit field of the window, and that field's sixteen bit patterns decode (finite;
  // -0 is 0) to the E2M1 values (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negations), B read as the format is
  // decode_fp4 of that field, the node the typed b4 -> e2m1 decode and the reference decoders build. Else
  // none (also for a NaN or infinite pattern). Exact: a finite enumeration. O(2^span x program nodes), each
  // program signature's table computed once.
  std::optional<Id> float_field_decode(Id root,const Resolve &mapper,unsigned w,unsigned f,unsigned e,unsigned bias) {
    const auto key=std::pair(root,"f"+std::to_string(w)+"."+std::to_string(f));
    if(auto it=float_fields.find(key);it!=float_fields.end())return it->second;
    float_fields.emplace(key,std::nullopt);
    std::vector<Instruction> ops;std::unordered_map<Id,unsigned> memo;
    {
      struct Mode {PackedDecodePass &p;~Mode(){p.bit_words=false;p.node_limit=max_nodes;p.arg_limit=8;}} mode{*this};
      bit_words=true;node_limit=256;arg_limit=64;
      if(!program(root,mapper,ops,memo))return {};
    }
    std::optional<Bits> first;Q low=0,high=0;
    for(const auto &step:ops)if(step.bits) {
      if(!first) {first=step.bits;high=Q(first->count);}
      if(step.bits->allocation!=first->allocation)return {};
      auto delta=arena.value(arena.sub(step.bits->address,first->address));
      if(!delta || delta->denominator()!=1)return {};
      low=std::min(low,*delta);high=std::max(high,*delta+Q(step.bits->count));
    }
    if(!first || high-low<4 || high-low>8)return {};
    const unsigned span=(high-low).numerator().convert_to<unsigned>();
    const Id base=arena.add({first->address,arena.constant(low)});
    std::string signature="float_field:"+std::to_string(w)+":"+std::to_string(f)+":"+std::to_string(e)+":"+std::to_string(bias)+":"+std::to_string(span);
    auto field=[&](const std::string &value) {signature+=std::to_string(value.size())+":"+value;};
    for(auto &step:ops) {
      const auto &node=arena.nodes[step.source];
      if(step.bits) {
        auto shift=arena.value(arena.sub(step.bits->address,base));
        if(!shift || shift->denominator()!=1 || *shift<0 || *shift+Q(step.bits->count)>Q(span))return {};
        step.bit_shift=shift->numerator().convert_to<unsigned>();
        field("bits");field(std::to_string(step.bit_shift));field(std::to_string(step.bits->count));
      } else {
        field(node.op);field(node.tag);field(std::to_string(node.data.size()));
        for(const auto &q:node.data)field(str(q));
        field(std::to_string(step.args.size()));
        for(unsigned arg:step.args)field(std::to_string(arg));
      }
    }
    auto found=float_tables.find(signature);
    if(found==float_tables.end()) {
      ++arena.stats["float_field_truth_tables"];
      std::optional<std::pair<unsigned,std::vector<Q>>> table;
      std::vector<Z> patterns;
      bool valid=true;
      for(unsigned input=0;valid && input<(1u<<span);++input) {
        std::vector<Q> values;values.reserve(ops.size());
        for(const auto &step:ops) {
          auto value=evaluate(step,values,input);
          if(!value || !small(*value)) {valid=false;break;}
          values.push_back(*value);
        }
        if(!valid)break;
        const Q &bits=values.back();
        if(bits.denominator()!=1 || bits<0 || bits>=Q(pow2(w))) {valid=false;break;}
        patterns.push_back(bits.numerator());
      }
      // The one four-bit field [k, k + 4) of the window that the bits depend on.
      for(unsigned k=0;valid && !table && k+4<=span;++k) {
        bool only=true;
        for(unsigned input=0;only && input<(1u<<span);++input)
          only=patterns[input]==patterns[((input>>k)&15u)<<k];
        if(!only)continue;
        std::vector<Q> decoded;
        for(unsigned code=0;code<16;++code) {
          const Z bits=patterns[code<<k];
          const Z exponent=(bits>>f)&(pow2(e)-1),fraction=bits&(pow2(f)-1);
          if(exponent==pow2(e)-1) {valid=false;break;}
          const Z scale=exponent-Z(bias+f);
          const Q power=scale>=0?Q(pow2(scale.convert_to<unsigned>())):Q(Z(1),pow2((-scale).convert_to<unsigned>()));
          const Q magnitude=exponent==0?Q(fraction)/Q(pow2(f+bias-1)):Q(pow2(f)+fraction)*power;
          decoded.push_back(((bits>>(w-1))&1)!=0?-magnitude:magnitude);
        }
        if(valid)table=std::pair(k,std::move(decoded));
      }
      found=float_tables.emplace(signature,valid?table:std::nullopt).first;
    } else ++arena.stats["float_field_table_cache_hits"];
    if(!found->second)return {};
    const auto &[k,values]=*found->second;
    const Q magnitudes[]={Q(0),Q(1,2),Q(1),Q(3,2),Q(2),Q(3),Q(4),Q(6)};
    for(unsigned code=0;code<16;++code)
      if(values[code]!=(code<8?magnitudes[code]:-magnitudes[code-8]))return {};
    const Id bits=arena.intern("packedbits",{arena.add({base,arena.constant(Q(k))})},{Q(4)},first->allocation,{true,false,true},std::pair(Q(0),Q(15)));
    const Id result=arena.intern("decode_fp4",{bits},{},"",{true,false,false},std::pair(Q(-6),Q(6)));
    ++arena.stats["float_field_fp4_decodes"];
    return float_fields[key]=result;
  }
  Id normalize(Id root,const Resolve &mapper) {
    const auto &n=arena.nodes[root];
    // Cheap rejection before memo allocation or any producer inspection.
    if((n.op!="add" && n.op!="select" && n.op!="signed" && n.op!="mul") ||
       n.args.size()>8 || !n.facts.finite || !n.bounds || n.bounds->first < -32 || n.bounds->second > 32)return root;
    // A full four-bit decoder must be capable of its entire output range.
    // Reject other bounded arithmetic before allocating or inspecting producers.
    bool signed_candidate=admits(Signed4) && n.bounds->first<=-8 && n.bounds->second>=7;
    bool fp4_candidate=admits(FP4) && n.bounds->first<=-6 && n.bounds->second>=6;
    if(!signed_candidate && !fp4_candidate)return root;
    return prove_decoder(root,mapper,signed_candidate,fp4_candidate);
  }
  // Only explicit importer boundaries use this entry. Shape recognition is a
  // candidate filter, never evidence of a decoder identity: the full bounded
  // program and all sixteen storage values must still pass below. Reference
  // Exp2/Select formulas need not carry expensive propagated interval facts.
  Id normalize_fp4_boundary(Id root,const Resolve &mapper) {
    const auto &n=arena.nodes[root];
    if(target!=FP4 || n.op!="select" || n.args.size()!=3 || !n.facts.finite)return root;
    return prove_decoder(root,mapper,false,true);
  }
  // The canonical affine field decode: scale * packedbits + offset, plain Arena arithmetic.
  Id affine_decode(Id bits,const Q &scale,const Q &offset) {
    return arena.add({arena.mul({arena.constant(scale),bits}),arena.constant(offset)});
  }
  struct AffineField {Id bits;Q scale,offset;};
  // Recognize affine_decode's result (scale * packedbits[4] + offset). O(1).
  std::optional<AffineField> affine_field(Id id) const {
    const auto &n=arena.nodes[id];
    const auto packed=[&](Id x){const auto &p=arena.nodes[x];return p.op=="packedbits" && p.args.size()==1 && p.data==std::vector<Q>{Q(4)};};
    if(packed(id))return AffineField{id,Q(1),Q(0)};
    if(n.op!="add" || n.args.size()!=2 || n.data.size()!=2)return {};
    for(unsigned j=0;j<2;++j)if(n.args[1-j]==arena.one && packed(n.args[j]))
      return AffineField{n.args[j],n.data[j],n.data[1-j]};
    return {};
  }
  Id prove_decoder(Id root,const Resolve &mapper,bool signed_candidate,bool fp4_candidate) {
    const auto &n=arena.nodes[root];
    if(auto it=normalized.find(root);it!=normalized.end())return it->second;
    normalized.emplace(root,root);++arena.stats["packed_decoder_candidates"];
    // A pure decoder commutes with selecting its storage bits. Reference INT4
    // commonly decodes both nibbles before selecting by the reduction parity.
    if(n.op=="select" && n.args.size()==3 && admits(Affine4)) {
      const auto yes=affine_field(n.args[1]),no=affine_field(n.args[2]);
      if(yes && no && yes->scale==no->scale && yes->offset==no->offset) {
        const auto &yb=arena.nodes[yes->bits],&nb=arena.nodes[no->bits];
        if(yb.tag==nb.tag) {
          Id address=select_address(n.args[0],yb.args[0],nb.args[0]);
          Id bits=arena.intern("packedbits",{address},{Q(4)},yb.tag,{true,false,true},std::pair(Q(0),Q(15)));
          Id result=affine_decode(bits,yes->scale,yes->offset);
          normalized[root]=result;++arena.stats["packed_decoder_selected_reads"];return result;
        }
      }
    }
    if(n.op=="select" && n.args.size()==3) {
      const auto &yes=arena.nodes[n.args[1]],&no=arena.nodes[n.args[2]];
      if(((signed_candidate && yes.op=="decode_s4") || (fp4_candidate && yes.op=="decode_fp4")) && yes.op==no.op &&
         yes.args.size()==1 && no.args.size()==1) {
        const auto &yb=arena.nodes[yes.args[0]],&nb=arena.nodes[no.args[0]];
        if(yb.op=="packedbits" && nb.op=="packedbits" && yb.tag==nb.tag &&
           yb.data==std::vector<Q>{Q(4)} && nb.data==yb.data) {
          Id address=select_address(n.args[0],yb.args[0],nb.args[0]);
          Id bits=arena.intern("packedbits",{address},{Q(4)},yb.tag,{true,false,true},std::pair(Q(0),Q(15)));
          Id result=arena.intern(yes.op,{bits},{},"",yes.facts,yes.bounds);
          normalized[root]=result;++arena.stats["packed_decoder_selected_reads"];return result;
        }
      }
    }
    std::vector<Instruction> ops;std::unordered_map<Id,unsigned> memo;
    if(!program(root,mapper,ops,memo))return root;
    std::optional<Bits> first;Q low=0,high=0;
    for(const auto &step:ops)if(step.bits) {
      if(!first) {first=step.bits;high=Q(first->count);}
      if(step.bits->allocation!=first->allocation)return root;
      auto delta=arena.value(arena.sub(step.bits->address,first->address));
      if(!delta || delta->denominator()!=1)return root;
      low=std::min(low,*delta);high=std::max(high,*delta+Q(step.bits->count));
    }
    if(!first || high-low!=4)return root;
    Id base=arena.add({first->address,arena.constant(low)});
    std::string signature;
    auto field=[&](const std::string &value) {signature+=std::to_string(value.size())+":"+value;};
    for(auto &step:ops) {
      const auto &node=arena.nodes[step.source];
      if(step.bits) {
        auto shift=arena.value(arena.sub(step.bits->address,base));
        if(!shift || shift->denominator()!=1 || *shift<0 || *shift+Q(step.bits->count)>4)return root;
        step.bit_shift=shift->numerator().convert_to<unsigned>();
        field("bits");field(std::to_string(step.bit_shift));field(std::to_string(step.bits->count));
      } else {
        field(node.op);field(node.tag);field(std::to_string(node.data.size()));
        for(const auto &q:node.data)field(str(q));
        field(std::to_string(step.args.size()));
        for(unsigned arg:step.args)field(std::to_string(arg));
      }
    }
    Pattern pattern{Unknown,0,0};
    if(auto it=patterns.find(signature);it!=patterns.end()) {pattern=it->second;++arena.stats["packed_decoder_pattern_cache_hits"];}
    else {
      bool signed4=true,fp4=true,affine=true;const Q magnitudes[]={Q(0),Q(1,2),Q(1),Q(3,2),Q(2),Q(3),Q(4),Q(6)};
      Q first_value=0,slope=0;
      for(unsigned input=0;input<16 && (signed4 || fp4 || affine);++input) {
        std::vector<Q> values;values.reserve(ops.size());
        for(const auto &step:ops) {
          auto value=evaluate(step,values,input);
          if(!value || !small(*value)) {signed4=fp4=affine=false;break;}
          values.push_back(*value);
        }
        if(!signed4 && !fp4 && !affine)break;
        Q observed=values.back();
        signed4 &= observed==Q(input<8?int(input):int(input)-16);
        fp4 &= observed==(input<8?magnitudes[input]:-magnitudes[input-8]);
        if(input==0)first_value=observed;
        else if(input==1)slope=observed-first_value;
        affine &= observed==first_value+slope*Q(int(input));
      }
      affine &= slope!=0;
      pattern={signed4?Signed4:(fp4?FP4:(affine?Affine4:Unknown)),slope,first_value};
      patterns.emplace(std::move(signature),pattern);
      ++arena.stats["packed_decoder_truth_tables"];
    }
    const Decoder decoder=pattern.decoder;
    if(decoder==Affine4) {
      if(!admits(Affine4))return root;
      Id bits=arena.intern("packedbits",{base},{Q(4)},first->allocation,{true,false,true},std::pair(Q(0),Q(15)));
      Id result=affine_decode(bits,pattern.scale,pattern.offset);
      normalized[root]=result;++arena.stats["packed_decoder_affine_replacements"];return result;
    }
    if(decoder==Unknown || !admits(decoder))return root;
    Id bits=arena.intern("packedbits",{base},{Q(4)},first->allocation,{true,false,true},std::pair(Q(0),Q(15)));
    Id result=arena.intern(decoder==Signed4?"decode_s4":"decode_fp4",{bits},{},"",{true,false,false},
                       decoder==Signed4?Bounds(std::pair(Q(-8),Q(7))):Bounds(std::pair(Q(-6),Q(6))));
    normalized[root]=result;++arena.stats["packed_decoder_replacements"];return result;
  }
};
} // namespace rg
