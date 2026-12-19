#pragma once
#include "core.hpp"

namespace rg {

inline auto Arena::known_bits(Id root) -> KnownBits {
  const Z mask=pow2(256)-1;
  auto exact=[&](Z v) {v=modz(v,pow2(256));return KnownBits{mask^v,v,true};};
  auto scale=[&](KnownBits k,const Q& c) {
    if(!k.integer || c.denominator()!=1)return KnownBits{};
    Z v=modz(c.numerator(),pow2(256));
    if(v==0)return exact(0);
    if((k.zero|k.one)==mask)return exact(k.one*v);
    if((v&(v-1))==0) {
      unsigned s=boost::multiprecision::lsb(v);
      return KnownBits{Z(((k.zero<<s)|(pow2(s)-1))&mask),Z((k.one<<s)&mask),true};
    }
    unsigned s=boost::multiprecision::lsb(v);
    return KnownBits{pow2(s)-1,0,true};
  };
  auto sum=[&](KnownBits l,KnownBits r) {
    if(!l.integer || !r.integer)return KnownBits{};
    KnownBits out{0,0,true};unsigned carries=1;
    for(unsigned b=0;b<256;++b) {
      Z bit=pow2(b);
      unsigned ls=(l.zero&bit)!=0?1:(l.one&bit)!=0?2:3;
      unsigned rs=(r.zero&bit)!=0?1:(r.one&bit)!=0?2:3;
      unsigned values=0,next=0;
      for(unsigned x=0;x<2;++x)for(unsigned y=0;y<2;++y)for(unsigned c=0;c<2;++c)
        if((ls&(1u<<x)) && (rs&(1u<<y)) && (carries&(1u<<c))) {
          unsigned v=x+y+c;values|=1u<<(v&1);next|=1u<<(v>>1);
        }
      if(values==1)out.zero|=bit;else if(values==2)out.one|=bit;
      carries=next;
    }
    return out;
  };
  // A Max fold with bounds is a predicate fold (boolean_fold_bounds): its value is its initial or
  // one instance of its body, so it has the bits both have (as a Select of the two).
  auto boolean_fold=[](const Node& n) {
    return n.op=="fold" && n.tag=="Max" && n.args.size()==2 && n.bounds.has_value();
  };
  // A Sum fold with an integer count of integer initial and body values is an integer. Only a
  // bounded Sum fold (the importer's range-checked integer folds) is descended, so floating
  // reductions are not walked.
  auto integer_sum=[](const Node& n) {
    return n.op=="fold" && n.tag=="Sum" && n.args.size()==2 && n.data.size()==2 && n.data[1].denominator()==1 &&
           n.bounds.has_value();
  };
  auto descends=[&](const Node& n) {
    return n.op=="add" || n.op=="mul" || n.op=="select" || n.op=="word_or" || n.op=="xor" ||
           n.op=="word" || n.op=="signed" || n.op=="extractbits" ||
           n.op=="constant_bit_mask" || n.op=="idiv" || n.op=="imod" || n.op=="word_shr" ||
           n.op=="word_shl" || n.op=="max" || n.op=="clamp" || n.op=="abs" || boolean_fold(n) || integer_sum(n);
  };
  std::vector<std::pair<Id,bool>> todo{{root,false}};
  while(!todo.empty()) {
    auto [id,ready]=todo.back();todo.pop_back();check();
    if(known_bits_cache.contains(id)){++stats["known_bits_cache_hits"];continue;}
    const auto& n=nodes[id];
    if(!ready && descends(n)) {
      todo.emplace_back(id,true);
      for(Id child:n.args)if(!known_bits_cache.contains(child))todo.emplace_back(child,false);
      continue;
    }
    auto child=[&](size_t j){return known_bits_cache.at(n.args.at(j));};
    KnownBits out;
    if(n.op=="const" && n.data[0].denominator()==1)out=exact(n.data[0].numerator());
    else if(n.op=="var" || n.op=="readbits" || n.op=="packedbits" || n.op=="floatbits" || n.op=="first_argmax" ||
            n.op=="compare" || n.op=="floor" || n.op=="ceil" || n.op=="round_even" ||
            n.op=="floor_quotient")out.integer=true;
    else if(n.op=="read") {
      auto split=n.tag.rfind('\n');std::string type=split==std::string::npos?"":n.tag.substr(split+1);
      out.integer=type.size()>1 && (type[0]=='u'||type[0]=='s'||type[0]=='b') &&
        std::all_of(type.begin()+1,type.end(),[](char c){return c>='0'&&c<='9';});
    }
    else if(n.op=="add") {
      out=exact(0);
      for(size_t j=0;j<n.args.size();++j)out=sum(out,scale(child(j),n.data[j]));
    } else if(n.op=="mul") {
      out=exact(1);
      for(size_t j=0;j<n.args.size();++j) {
        auto k=child(j);
        if(!k.integer || !out.integer){out={};break;}
        if((out.zero|out.one)==mask)out=scale(k,Q(out.one));
        else if((k.zero|k.one)==mask)out=scale(out,Q(k.one));
        else out={0,0,true};
      }
      out=scale(out,n.data[0]);
    } else if(n.op=="select") {
      auto l=child(1),r=child(2);out={Z(l.zero&r.zero),Z(l.one&r.one),l.integer&&r.integer};
    } else if(boolean_fold(n)) {
      auto l=child(0),r=child(1);out={Z(l.zero&r.zero),Z(l.one&r.one),l.integer&&r.integer};
      if(out.integer)++stats["boolean_fold_integer_bits"];
    } else if(integer_sum(n)) {
      out.integer=child(0).integer && child(1).integer;
    } else if(n.op=="word_or") {
      auto l=child(0),r=child(1);out={Z(l.zero&r.zero),Z(l.one|r.one),true};
    } else if(n.op=="xor" && n.args.size()==2) {
      // XOR of two nonnegative integers (Arena::bitxor): a bit is known where both operand
      // bits are known, zero where they agree and one where they differ.
      auto l=child(0),r=child(1);
      if(l.integer && r.integer)
        out={Z((l.zero&r.zero)|(l.one&r.one)),Z((l.zero&r.one)|(l.one&r.zero)),true};
    } else if(n.op=="word" || n.op=="signed" || n.op=="extractbits" || n.op=="constant_bit_mask") {
      out=child(0);out.integer=true;
      if(n.op=="constant_bit_mask") {
        Z m=modz(n.data[0].numerator(),pow2(256));out.zero|=mask^m;out.one&=m;
      } else {
        unsigned lo=n.op=="extractbits"?n.data[0].numerator().convert_to<unsigned>():0;
        unsigned w=n.data[n.op=="extractbits"?1:0].numerator().convert_to<unsigned>();
        if(w>0 && w<=256 && lo<=256-w) {
          Z m=pow2(w)-1;out.zero=(out.zero>>lo)&m;out.one=(out.one>>lo)&m;
          if(n.op!="signed")out.zero|=mask^m;
          else if((out.zero&pow2(w-1))!=0)out.zero|=mask^m;
          else if((out.one&pow2(w-1))!=0)out.one|=mask^m;
        } else out={0,0,true};
      }
    } else if(n.op=="idiv" || n.op=="imod") {
      out.integer=n.op=="idiv" || child(0).integer;
      Z d=n.data[0].numerator();
      if(out.integer && child(0).integer && d>0 && (d&(d-1))==0) {
        unsigned s=boost::multiprecision::msb(d);
        if(s<256) {
          if(n.op=="imod") {Z m=pow2(s)-1;out={Z((child(0).zero&m)|(mask^m)),Z(child(0).one&m),true};}
          else out={Z(child(0).zero>>s),Z(child(0).one>>s),true};
        }
      }
    } else if(n.op=="word_shr" || n.op=="word_shl")out.integer=true;
    // |x| of an integer is an integer (its bits are not tracked).
    else if(n.op=="abs")out.integer=child(0).integer;
    else if(n.op=="max" || n.op=="clamp") {
      out.integer=std::all_of(n.args.begin(),n.args.end(),[&](Id x){return known_bits_cache.at(x).integer;});
      for(const auto& d:n.data)out.integer &= d.denominator()==1;
    }
    // Intersect with the shared high prefix of a proven integer interval.
    if(out.integer && n.bounds) {
      Z lo=floorq(n.bounds->first),hi=floorq(n.bounds->second);
      if(lo<=hi && floorz(lo,pow2(256))==floorz(hi,pow2(256))) {
        lo=modz(lo,pow2(256));hi=modz(hi,pow2(256));Z differing=lo^hi;
        Z prefix=differing==0?mask:Z(mask^(pow2(boost::multiprecision::msb(differing)+1)-1));
        out.one|=lo&prefix;out.zero|=(mask^lo)&prefix;
      }
    }
    if(!out.integer)out={};
    known_bits_cache.emplace(id,std::move(out));++stats["known_bits_nodes"];
    stats["known_bits_edges"]+=descends(n)?n.args.size():0;
  }
  return known_bits_cache.at(root);
}

inline auto Arena::word_or(Id lhs,Id rhs,unsigned width) -> Id {
  if(width==0 || width>256)throw Unsupported("word OR width");
  Z mask=pow2(width)-1;
  // Typed integer inputs; substitution may enlarge their coordinate range.
  for(Id* operand:{&lhs,&rhs}) {
    auto b=nodes[*operand].bounds;
    if(!b || b->first<0 || b->second>Q(mask))*operand=imod(*operand,pow2(width));
  }
  if(lhs==rhs || rhs==zero)return lhs;
  if(lhs==zero)return rhs;
  const auto pair=[&](Id p,Id q) -> Id {
    if(p==q || q==zero)return p;
    if(p==zero)return q;
    auto l=known_bits(p),r=known_bits(q);
    Z ones=(l.one|r.one)&mask, zeros=(l.zero&r.zero)&mask;
    if((ones|zeros)==mask)return constant(Q(ones));
    if(((mask^l.zero)&(mask^r.zero)&mask)==0) {
      ++stats["disjoint_integer_or_fields"];return add({p,q});
    }
    if(q<p)std::swap(p,q);
    return intern("word_or",{p,q},{Q(width)},"",{true,false,true},std::pair(Q(ones),Q(mask^zeros)));
  };
  // Rule (OR chain normal form): OR is associative, commutative and idempotent, so a chain of
  // same-width word_or nodes is the OR of its distinct leaves in any grouping. A chain (at most
  // or_chain_leaf_limit leaves) is rebuilt as the left fold of its leaves in Id
  // order, so (a | b) | c and a | (b | c) are one node. Exact. O(leaves log leaves) per call; a
  // chain grown one leaf at a time reuses its interned prefix.
  constexpr size_t or_chain_leaf_limit=64;
  if(nodes[lhs].op=="word_or" || nodes[rhs].op=="word_or") {
    std::vector<Id> leaves, stack{rhs,lhs};
    bool bounded=true;
    while(!stack.empty() && bounded) {
      const Id id=stack.back();stack.pop_back();
      const auto &n=nodes[id];
      if(n.op=="word_or" && n.args.size()==2 && n.data.size()==1 && n.data[0]==Q(width)) {
        stack.push_back(n.args[1]);stack.push_back(n.args[0]);
      } else leaves.push_back(id);
      bounded=leaves.size()+stack.size()<=or_chain_leaf_limit;
    }
    if(bounded) {
      std::sort(leaves.begin(),leaves.end());leaves.erase(std::unique(leaves.begin(),leaves.end()),leaves.end());
      Id acc=leaves[0];
      for(size_t i=1;i<leaves.size();++i)acc=pair(acc,leaves[i]);
      ++stats["or_chain_normal_forms"];
      return acc;
    }
  }
  return pair(lhs,rhs);
}

// PTX shr: the u32 shift count is clamped, never taken modulo width.
// The source is already interpreted in the declared signed/unsigned type.
inline auto Arena::word_shr(Id source, Id shift, unsigned width, bool sign) -> Id {
  if(width==0 || width>256) throw Unsupported("right shift width");
  auto sb=nodes[shift].bounds;
  if(!sb || sb->first<0) throw Unsupported("right shift requires unsigned count");
  // Compose only the immediate, same-width unsigned operation. The input
  // word and both counts must still have their typed integer semantics.
  // The synthesized count is an ideal integer sum: wrapping it to u32 would
  // turn e.g. UINT32_MAX + 1 into zero, contrary to two clamped PTX shifts.
  const auto &inner=nodes[source];
  if(!sign && inner.op=="word_shr" && inner.args.size()==2 && inner.data.size()==2 &&
     inner.data[0]==Q(width) && inner.data[1]==0) {
    const auto args=inner.args;
    const auto original_bounds=nodes[args[0]].bounds, first_bounds=nodes[args[1]].bounds;
    if(original_bounds && original_bounds->first>=0 && original_bounds->second<Q(pow2(width)) &&
       first_bounds && first_bounds->first>=0 && nodes[args[0]].facts.finite &&
       nodes[args[1]].facts.finite && nodes[shift].facts.finite &&
       known_bits(args[0]).integer && known_bits(args[1]).integer && known_bits(shift).integer) {
      source=args[0]; shift=add({args[1],shift}); sb=nodes[shift].bounds;
      ++stats["unsigned_nested_shift_compositions"];
    }
  }
  if(auto s=value(shift)) {
    if(s->denominator()!=1) throw Unsupported("noninteger right shift count");
    unsigned amount=*s>=Q(width)?width:s->numerator().convert_to<unsigned>();
    if(auto v=value(source);v && v->denominator()==1)
      return constant(Q(floorz(v->numerator(),pow2(amount))));
    if(!sign && nodes[source].op=="readbits")
      return amount>=width?zero:bit_slice(source,amount,width-amount);
    return idiv(source,pow2(amount));
  }
  if(source==zero)return zero;
  if(sb->first>=Q(width))return sign?idiv(source,pow2(width)):zero;
  Q type_lo=sign?Q(-pow2(width-1)):Q(0),type_hi=sign?Q(pow2(width-1)-1):Q(pow2(width)-1);
  Bounds result=std::pair(type_lo,type_hi);
  auto source_bounds=nodes[source].bounds;
  if(source_bounds && nodes[source].facts.finite && source_bounds->first>=type_lo && source_bounds->second<=type_hi) {
    Z lo=-floorq(-source_bounds->first),hi=floorq(source_bounds->second);
    Z first=-floorq(-sb->first),last=floorq(sb->second);
    if(lo<=hi && first<=last) {
      unsigned s0=first>=Z(width)?width:first.convert_to<unsigned>();
      unsigned s1=last>=Z(width)?width:last.convert_to<unsigned>();
      Z a=floorz(lo,pow2(s0)),b=floorz(lo,pow2(s1));
      Z c=floorz(hi,pow2(s0)),d=floorz(hi,pow2(s1));
      result=std::pair(Q(std::min(a,b)),Q(std::max(c,d)));
      ++stats["word_shift_range_transfers"];
    }
  }
  return intern("word_shr",{source,shift},{Q(width),Q(sign)},"",
                {nodes[source].facts.finite,result->first>0,result->first>=0},result);
}

// PTX shl.bW: d = a * 2^s mod 2^W for the u32 count s < W, and 0 for s >= W (the count is clamped
// at the word width, never taken modulo it). source is a W-bit word in [0, 2^W), shift a nonnegative
// integer. A constant count is the exact product (reduced modulo 2^W only when its bounds may wrap);
// a symbolic count is the word_shl node, whose bits shifted_word_bit reads. Its bounds: the largest
// nonzero result is source * 2^min(s, W-1) when that cannot wrap, else 2^W - 1. O(1).
inline auto Arena::word_shl(Id source, Id shift, unsigned width) -> Id {
  if(width==0 || width>256) throw Unsupported("left shift width");
  const Z modulus=pow2(width);
  const auto source_bounds=nodes[source].bounds, shift_bounds=nodes[shift].bounds;
  if(!nodes[source].facts.finite || !source_bounds || source_bounds->first<0 ||
     source_bounds->second>=Q(modulus) || !known_bits(source).integer)
    throw Unsupported("left shift source must be a word");
  if(!nodes[shift].facts.finite || !shift_bounds || shift_bounds->first<0 || !known_bits(shift).integer)
    throw Unsupported("left shift requires unsigned count");
  if(auto s=value(shift)) {
    if(*s>=Q(width)) {++stats["clamped_left_shifts"];return zero;}
    const Id product=mul({source,constant(Q(pow2(s->numerator().convert_to<unsigned>())))});
    const auto b=nodes[product].bounds;
    return b && b->first>=0 && b->second<Q(modulus)?product:imod(product,modulus);
  }
  if(source==zero || shift_bounds->first>=Q(width)) return zero;
  const unsigned top=shift_bounds->second>=Q(width-1)?width-1:floorq(shift_bounds->second).convert_to<unsigned>();
  const Q largest=source_bounds->second*Q(pow2(top));
  ++word_shl_requests;++stats["symbolic_left_shifts"];
  return intern("word_shl",{source,shift},{Q(width)},"",{true,false,true},
                std::pair(Q(0),largest<Q(modulus)?largest:Q(modulus-1)));
}

// Shared signed reinterpretation for import and all reconstruction paths.
// Operands are integer values; modulo width is retained unless range proves
// it irrelevant. No recursive polynomial/modulo expansion is necessary.
inline auto Arena::signed_word(Id source,unsigned width) -> Id {
  if(width==0 || width>256)throw Unsupported("signed word width");
  Z modulus=pow2(width),half=pow2(width-1);
  if(auto v=value(source);v && v->denominator()==1) {
    Z bits=modz(v->numerator(),modulus);
    return constant(Q(bits<half?bits:Z(bits-modulus)));
  }
  auto b=nodes[source].bounds;
  if(nodes[source].facts.finite && b && b->first>=Q(-half) && b->second<Q(half))return source;
  // signed(word(x, w), w) = x for an integer x inside [-2^(w-1), 2^(w-1)) (signed_arm), and
  // signed(select(c, A, B), w) = select(c, signed(A, w), signed(B, w)): the reinterpretation
  // applies to whichever arm is taken; used when both arms resolve without a signed shell.
  // Inspects one shell. Exact.
  if(auto direct=signed_arm(source,width)) {++stats["signed_word_identities"];return *direct;}
  // Rule (remainder multiple inside a 64-bit sum): signed(s, 64) depends only on s modulo
  // 2^64, so in a sum s (read through word shells word(s, W), W >= 64) a term c * imod(y, d) with integers c
  // and d > 0, 2^64 dividing c d, and y a finite integer may be c * y: c imod(y, d) = c y - (c d) floor(y / d).
  // Likewise c * signed(y, v) with 2^64 dividing c 2^v (y plus a multiple of 2^v),
  // e.g. a signed read signed(atom, 64) of a shared parameter word inside a 64-bit pointer sum.
  // E.g. a reference's int64 pointer base + (off * k) (the product wrapped before the add: k imod(off, 2^64 / k))
  // and a kernel's mad.lo.s64 off, k, base meet in one node. The same rule as Importer::word's remainder
  // multiple. Only at width 64 (64-bit address and offset arithmetic). Exact. O(terms).
  if(width==64) {
    Id summed=source;
    while(nodes[summed].op=="word" && nodes[summed].args.size()==1 && nodes[summed].data.size()==1 &&
          nodes[summed].data[0].denominator()==1 && nodes[summed].data[0]>=Q(width))
      summed=nodes[summed].args[0];
    if(nodes[summed].op=="add") {
      const auto parts=terms(summed);
      const auto multiple=[&](const std::pair<Id,Q> &t) {
        const auto &u=nodes[t.first];
        if(t.second.denominator()!=1 || u.args.size()!=1 || u.data.size()!=1 || u.data[0].denominator()!=1 ||
           u.data[0]<=0)
          return false;
        // imod(y, d) is y - d floor(y / d); signed(y, v) is y plus a multiple of 2^v.
        Z d;
        if(u.op=="imod") d=u.data[0].numerator();
        else if(u.op=="signed" && u.data[0]<=Q(256)) d=pow2(u.data[0].numerator().convert_to<unsigned>());
        else return false;
        if(modz(t.second.numerator()*d,modulus)!=0) return false;
        return nodes[u.args[0]].facts.finite && known_bits(u.args[0]).integer;
      };
      if(std::any_of(parts.begin(),parts.end(),multiple)) {
        std::vector<Id> rebuilt;
        for(const auto &t:parts)
          rebuilt.push_back(mul({constant(t.second),multiple(t)?nodes[t.first].args[0]:t.first}));
        ++stats["signed_remainder_multiple_sums"];
        return signed_word(add(std::move(rebuilt)),width);
      }
    }
  }
  // Rule (signed scaled Boolean): for c * B with an integer B in {0, 1} and an integer
  // constant c, signed(c * B, w) = signed(c, w) * B (both are 0 at B = 0 and signed(c, w) at B = 1), e.g.
  // the sign bit x & 0x80000000 of an s32 read as -2^31 [x < 0]. Exact. O(1).
  if(nodes[source].op=="mul" && nodes[source].args.size()==1 && nodes[source].data.size()==1 &&
     nodes[source].data[0].denominator()==1) {
    const Id boolean=nodes[source].args[0];const Q scale=nodes[source].data[0];
    const auto &range=nodes[boolean].bounds;
    if(nodes[boolean].facts.finite && range && range->first>=0 && range->second<=1 && known_bits(boolean).integer) {
      const Z bits=modz(scale.numerator(),modulus);
      ++stats["signed_scaled_booleans"];
      return mul({constant(Q(bits<half?bits:Z(bits-modulus))),boolean});
    }
  }
  // Rule (signed top field of a shifted word): for c = 2^s with 1 <= s < w and an integer
  // u >= 0, signed(c * u, w) = c * (v - 2^k floor(v / 2^(k-1))) with k = w - s and v = u mod 2^k (v = u
  // when u < 2^k): c * u mod 2^w = c * v, and c * v >= 2^(w-1) exactly when v >= 2^(k-1), where the signed
  // value is c * v - 2^w = c * (v - 2^k). This is the sign extension of a k-bit field moved to the top of a
  // word (shl, then shr.s by s): floor(signed(c * u, w) / c) is the field's two's-complement value, the
  // form a reference's decode `where(v >= 2^(k-1), v - 2^k, v)` and an s8 read take (importer
  // twos_complement_value). A truncation word(y, W) with W >= w is read through (y mod 2^W mod 2^w =
  // y mod 2^w). Only for fields of at most 16 bits. Exact. O(1).
  {
    Id shifted=source;
    while(nodes[shifted].op=="word" && nodes[shifted].args.size()==1 && nodes[shifted].data.size()==1 &&
          nodes[shifted].data[0]>=Q(width))
      shifted=nodes[shifted].args[0];
    const auto &m=nodes[shifted];
    if(m.op=="mul" && m.args.size()==1 && m.data.size()==1 && m.data[0].denominator()==1 && m.data[0]>=2 &&
       m.data[0]<Q(modulus)) {
      const Z c=m.data[0].numerator();
      const unsigned shift=boost::multiprecision::msb(c);
      const unsigned field=width-shift;
      const Id u=m.args[0];
      const auto &range=nodes[u].bounds;
      if(c==pow2(shift) && field<=16 && nodes[u].facts.finite && range && range->first>=0 && known_bits(u).integer) {
        const Id v=range->second<Q(pow2(field))?u:imod(u,pow2(field));
        ++stats["signed_shifted_fields"];
        return mul({constant(Q(c)),sub(v,mul({constant(Q(pow2(field))),idiv(v,pow2(field-1))}))});
      }
    }
  }
  // Rule (signed Select with a constant arm): signed(select(c, A, B), w) =
  // select(c, signed(A, w), signed(B, w)) pointwise; applied when one arm is a constant (its signed value
  // needs no shell) so the other arm keeps the shared signed(B, w) node, e.g. select(c, 2^32 - 1, word)
  // = select(c, -1, signed(word)). Exact. O(1) plus one signed_word of the other arm.
  if(nodes[source].op=="select" && nodes[source].args.size()==3) {
    const auto arms=nodes[source].args;
    if(value(arms[1]) || value(arms[2])) {
      ++stats["signed_word_constant_arm_selects"];
      return select(arms[0],signed_word(arms[1],width),signed_word(arms[2],width),true);
    }
  }
  if(nodes[source].op=="select" && nodes[source].args.size()==3) {
    const auto arms=nodes[source].args;
    const auto yes=signed_arm(arms[1],width), no=signed_arm(arms[2],width);
    if(yes && no) {++stats["signed_word_select_arms"];return select(arms[0],*yes,*no,true);}
  }
  // Rule (symmetric residues of an integer sum): for s = sum_j c_j t_j with integer
  // coefficients c_j (the constant term included) and integer-valued finite t_j, let c'_j be c_j reduced
  // modulo 2^w into [-2^(w-1), 2^(w-1)) and s' = sum_j c'_j t_j. Then s' = s (mod 2^w), and when the bounds
  // of s' lie inside [-2^(w-1), 2^(w-1)), s' is the signed representative of s, so signed(s, w) = s'.
  // E.g. a sign-extended nibble truncated to a byte, n + 240 [n >= 8] read as s8, is n - 16 [n >= 8].
  // Exact. O(terms of s).
  if(nodes[source].op=="add" && nodes[source].args.size()==nodes[source].data.size() && nodes[source].args.size()<=64 &&
     nodes[source].facts.finite) {
    const auto terms=nodes[source].args; const auto coefficients=nodes[source].data;
    bool integral=true, changed=false;
    std::vector<Id> reduced;
    for(size_t j=0;j<terms.size() && integral;++j) {
      if(coefficients[j].denominator()!=1 || !nodes[terms[j]].facts.finite || !known_bits(terms[j]).integer) {integral=false;break;}
      Z c=modz(coefficients[j].numerator(),modulus);
      if(c>=half)c-=modulus;
      if(Q(c)!=coefficients[j])changed=true;
      if(c!=0)reduced.push_back(mul({constant(Q(c)),terms[j]}));
    }
    if(integral && changed) {
      const Id candidate=add(std::move(reduced));
      const auto &range=nodes[candidate].bounds;
      if(nodes[candidate].facts.finite && range && range->first>=Q(-half) && range->second<Q(half)) {
        ++stats["signed_symmetric_residue_sums"];
        return candidate;
      }
    }
  }
  // Rule (integer wrap normal form): for an integer x and v >= w, signed(word(x, v), w) and
  // signed(imod(x, d), w) with 2^w | d are signed(word(x, w), w): each shell is congruent to x modulo its
  // modulus, so modulo 2^w (which divides it) as well, and the signed reinterpretation at width w depends only
  // on its operand modulo 2^w. A stack of such shells is stripped to x and rebuilt as the one shell word(x, w),
  // the form signed_word gives a reference's (C).to(int32), so a
  // kernel's signed(imod(C, 2^32)) and that reference meet in one node. Applied after the rules above (which
  // do not rewrite a bare shell) and only when the source is not already that one shell; the rebuilt shell
  // takes every rule once more (the truncated-sum rule reads through it). Integrality: signed_word's
  // operands are integer values; an integer imod(x, d) = x - d floor(x / d) makes x an integer. Exact.
  // O(shells) plus one signed_word.
  {
    Id inner=source;
    for(;;) {
      const auto &m=nodes[inner];
      if(m.args.size()!=1 || m.data.size()!=1 || m.data[0].denominator()!=1 || m.data[0]<=0) break;
      if(m.op=="word" && m.data[0]>=Q(width)) {inner=m.args[0];continue;}
      if(m.op=="imod" && modz(m.data[0].numerator(),modulus)==0) {inner=m.args[0];continue;}
      break;
    }
    if(inner!=source) {
      const Id shell=intern("word",{inner},{Q(width)},"",{nodes[inner].facts.finite,false,true},std::pair(Q(0),Q(modulus-1)));
      if(shell!=source) {
        ++stats["signed_wrap_shell_normal_forms"];
        return signed_word(shell,width);
      }
    }
  }
  Id bits=source;
  // Rule (truncation of an integer sum): for an add or mul node S = sum c_i t_i + c_0 with
  // integer coefficients and finite integer terms t_i, the w-bit truncation S mod 2^w is imod(S', 2^w) with
  // S' the sum of the coefficients reduced to [0, 2^w) (congruent to S modulo 2^w), the canonical remainder
  // Arena::imod builds. So mul.lo.s32 x, c (c negative as s32) and a reference's (a * x) mod 2^32 with
  // a = c (mod 2^32) are one node, and so are the wrapped counter sums of both sides. Both denote S mod 2^w.
  // A plain node (a read, a conversion) keeps the word shell. Exact. O(terms) plus imod.
  // A truncation word(S, W) with W >= w is read through: (S mod 2^W) mod 2^w = S mod 2^w, so
  // signed(word(S, W), w) (an importer's wrapped mul.lo.s32 / shl.b32 result reinterpreted as s32) and
  // signed(S, w) (a reference's (a * x).to(int32)) are the same node.
  Id summed=source;
  while(nodes[summed].op=="word" && nodes[summed].args.size()==1 && nodes[summed].data.size()==1 &&
        nodes[summed].data[0].denominator()==1 && nodes[summed].data[0]>=Q(width))
    summed=nodes[summed].args[0];
  const auto &arithmetic=nodes[summed];
  const auto range=summed==source?b:arithmetic.bounds;
  bool integral=(arithmetic.op=="add" || arithmetic.op=="mul") &&
                (!range || range->first<0 || range->second>=Q(modulus));
  std::vector<std::pair<Id,Q>> parts;
  if(integral) {
    if(summed!=source)++stats["truncated_sum_word_shells"];
    parts=terms(summed);
    for(const auto &[t,c]:parts)
      integral=integral && c.denominator()==1 && (t==one || (nodes[t].facts.finite && known_bits(t).integer));
  }
  if(integral) {
    std::vector<Id> reduced;
    for(const auto &[t,c]:parts)
      if(const Z r=modz(c.numerator(),modulus);r!=0)reduced.push_back(mul({constant(Q(r)),t}));
    bits=imod(add(std::move(reduced)),modulus);
    b=nodes[bits].bounds;
    ++stats["truncated_sum_remainders"];
  } else if(!b || b->first<0 || b->second>=Q(modulus)) {
    bits=intern("word",{source},{Q(width)},"",{nodes[source].facts.finite,false,true},
                std::pair(Q(0),Q(modulus-1)));
    b=nodes[bits].bounds;
  }
  if(nodes[bits].facts.finite && b && b->second<Q(half))return bits;
  if(nodes[bits].facts.finite && b && b->first>=Q(half))return sub(bits,constant(Q(modulus)));
  return intern("signed",{bits},{Q(width)},"",{nodes[bits].facts.finite,false,false},
                std::pair(Q(-half),Q(half-1)));
}

// The signed value at width w of x where no signed shell is needed: a constant's, or y for x = y
// or x = word(y, w) with y an integer inside [-2^(w-1), 2^(w-1)) (the word is y modulo 2^w, and the
// signed reinterpretation is the representative of that class in the signed range). O(1).
inline auto Arena::signed_arm(Id x,unsigned width) -> std::optional<Id> {
  const Z half=pow2(width-1), modulus=pow2(width);
  if(auto v=value(x)) {
    if(v->denominator()!=1) return {};
    const Z bits=modz(v->numerator(),modulus);
    return constant(Q(bits<half?bits:Z(bits-modulus)));
  }
  Id inner=x;
  {
    const auto &n=nodes[x];
    if(n.op=="word" && n.args.size()==1 && n.data.size()==1 && n.data[0]==Q(width)) inner=n.args[0];
    // imod(y, 2^w) is y modulo 2^w as word(y, w) is.
    if(n.op=="imod" && n.args.size()==1 && n.data.size()==1 && n.data[0]==Q(modulus)) inner=n.args[0];
  }
  const auto b=nodes[inner].bounds;
  if(nodes[inner].facts.finite && b && b->first>=Q(-half) && b->second<Q(half) && known_bits(inner).integer)
    return inner;
  return {};
}

} // namespace rg
