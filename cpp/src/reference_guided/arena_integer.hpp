#pragma once
#include "core.hpp"

namespace rg {

// readbits is a little-endian byte view (bit_slice above reads bits [8k, 8k+8) of R_W(a) as
// R_8(a+k)). So a sum of adjacent views of one allocation, sum_i 2^(8 o_i) R_(w_i)(a + o_i) with
// o_0 = 0 and o_(i+1) = o_i + w_i/8, is the single view R_W(a), W = sum_i w_i <= 256: both are
// sum_k 2^(8k) byte(a+k). Anything else is not a view. O(terms).
inline auto Arena::concatenated_byte_view(Id source) -> std::optional<Id> {
  if(nodes[source].op=="readbits")return source;
  const auto args=nodes[source].args;const auto data=nodes[source].data;
  if(nodes[source].op!="add" || args.size()<2 || args.size()!=data.size())return {};
  std::vector<std::pair<unsigned,Id>> parts;
  for(size_t i=0;i<args.size();++i) {
    const auto &view=nodes[args[i]];
    if(data[i].denominator()!=1 || data[i]<=0 || view.op!="readbits" || view.args.size()!=1 ||
       view.data.size()!=1)return {};
    const Z coefficient=data[i].numerator();
    if((coefficient&(coefficient-1))!=0)return {};
    const unsigned shift=boost::multiprecision::msb(coefficient);
    if(shift%8)return {};
    parts.emplace_back(shift,args[i]);
  }
  std::sort(parts.begin(),parts.end());
  const std::string tag=nodes[parts.front().second].tag;
  const Id base=nodes[parts.front().second].args[0];
  unsigned next=0;
  for(const auto &[shift,view]:parts) {
    const Q bits=nodes[view].data[0];
    if(shift!=next || nodes[view].tag!=tag || bits.denominator()!=1 || bits<=0 ||
       modz(bits.numerator(),8)!=0 || bits>Q(256-next))return {};
    if(shift && nodes[view].args[0]!=add({base,constant(Q(shift/8))}))return {};
    next+=bits.numerator().convert_to<unsigned>();
  }
  ++stats["concatenated_byte_views"];
  return intern("readbits",{base},{Q(next)},tag,{true,false,true},std::pair(Q(0),Q(pow2(next)-1)));
}

// Bits [lo, lo+count) of word_shr(V, s), V a byte view R_W(a) (or a concatenation of adjacent
// views) no wider than the shifted word, are R_count(a + s/8 + lo/8) when lo and count are byte
// multiples, s is an integer multiple of 8 and 0 <= s, s + lo + count <= W: PTX shr then shifts
// exactly (its clamp at the word width is not reached) and the slice selects whole bytes of V.
// A constant s is already reduced by word_shr. O(terms of V).
inline auto Arena::shifted_byte_view_slice(Id source,unsigned lo,unsigned count) -> std::optional<Id> {
  const auto args=nodes[source].args;const auto data=nodes[source].data;
  if(nodes[source].op!="word_shr" || args.size()!=2 || data.size()!=2 || data[1]!=0 ||
     lo%8 || count%8 || !count || value(args[1]))return {};
  const auto view=concatenated_byte_view(args[0]);
  if(!view || nodes[*view].data[0]>data[0])return {};
  const Id shift=args[1];
  const auto shift_bounds=nodes[shift].bounds;
  if(!shift_bounds || shift_bounds->first<0 || !nodes[shift].facts.finite ||
     shift_bounds->second+Q(lo)+Q(count)>nodes[*view].data[0])return {};
  const auto shift_bits=known_bits(shift);
  if(!shift_bits.integer || (shift_bits.zero&7)!=7)return {};
  const std::string tag=nodes[*view].tag;
  const Id address=add({nodes[*view].args[0],idiv(shift,8),constant(Q(lo/8))});
  ++stats["shifted_byte_view_slices"];
  return intern("readbits",{address},{Q(count)},tag,{true,false,true},std::pair(Q(0),Q(pow2(count)-1)));
}

// gcd of d and every integer coefficient of ts; 1 when a coefficient is not
// an integer.
inline auto Arena::common_factor(const std::vector<std::pair<Id, Q>> &ts, Z d) -> Z {
  for (const auto &[_, c] : ts) {
    if (c.denominator() != 1)
      return 1;
    d = gcdz(d, c.numerator());
  }
  return d;
}

// n = a*X + R (the low digit split of a sum by a divisor d): a > 1 divides d, X = sum of (c/a)*t over
// the terms c*t of n whose coefficient a divides, R = the other terms, every term a finite integer
// and R's interval inside [0, a). Candidates a are the coefficient magnitudes dividing d, largest
// first; the first one that fits is returned. Builds X and R only for that one. O(terms^2), at most
// low_digit_terms terms.
struct LowDigits { Id high = invalid, low = invalid; Z scale = 0; };
constexpr size_t low_digit_terms = 16;
inline std::optional<LowDigits> low_digit_split(Arena &a, const std::vector<std::pair<Id, Q>> &ts, const Z &d) {
  if (ts.size() < 2 || ts.size() > low_digit_terms) return {};
  std::vector<Z> candidates;
  for (const auto &[t, c] : ts) {
    if (c.denominator() != 1) return {};
    const Z m = boost::multiprecision::abs(c.numerator());
    if (m > 1 && m < d && modz(d, m) == 0) candidates.push_back(m);
  }
  if (candidates.empty()) return {};
  for (const auto &[t, c] : ts)
    if (t != a.one && (!a.nodes[t].facts.finite || !a.known_bits(t).integer)) return {};
  std::sort(candidates.rbegin(), candidates.rend());
  candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
  for (const Z &scale : candidates) {
    Q low(0), high(0);
    bool bounded = true, any_high = false, any_low = false;
    for (const auto &[t, c] : ts) {
      if (modz(c.numerator(), scale) == 0) { any_high = true; continue; }
      any_low = true;
      const auto &b = a.nodes[t].bounds;
      if (!b) { bounded = false; break; }
      const Q l = c * b->first, h = c * b->second;
      low += std::min(l, h); high += std::max(l, h);
    }
    if (!bounded || !any_high || !any_low || low < 0 || high >= Q(scale)) continue;
    std::vector<Id> xs, rs;
    for (const auto &[t, c] : ts) {
      if (modz(c.numerator(), scale) == 0) xs.push_back(a.mul({a.constant(c / Q(scale)), t}));
      else rs.push_back(a.mul({a.constant(c), t}));
    }
    return LowDigits{a.add(std::move(xs)), a.add(std::move(rs)), scale};
  }
  return {};
}

// The two digits of one word in a sum, for a quotient or remainder by d: terms
// c1 idiv(x, e) and c2 imod(x, e) of the same finite integer x and divisor e > 1, integer coefficients,
// with c1 = c2 e (mod d). Since x = e idiv(x, e) + imod(x, e), their sum is c2 x + d k idiv(x, e) with
// the integer k = (c1 - c2 e) / d. The first quotient term (in term order) with such a partner is
// returned. O(terms^2), at most digit_pair_terms terms.
struct DigitPair { size_t quotient = 0, remainder = 0; Id x = invalid; Z k = 0; };
constexpr size_t digit_pair_terms = 32;
inline std::optional<DigitPair> digit_pair(Arena &a, const std::vector<std::pair<Id, Q>> &ts, const Z &d) {
  if (ts.size() < 2 || ts.size() > digit_pair_terms) return {};
  const auto digit = [&](size_t i, const char *op) {
    const auto &n = a.nodes[ts[i].first];
    return ts[i].second.denominator() == 1 && n.op == op && n.args.size() == 1 && n.data.size() == 1 &&
           n.data[0].denominator() == 1 && n.data[0] > 1;
  };
  for (size_t i = 0; i < ts.size(); ++i) {
    if (!digit(i, "idiv")) continue;
    const auto &h = a.nodes[ts[i].first];
    const Id x = h.args[0];
    const Z e = h.data[0].numerator();
    for (size_t j = 0; j < ts.size(); ++j) {
      if (j == i || !digit(j, "imod")) continue;
      const auto &l = a.nodes[ts[j].first];
      if (l.args[0] != x || l.data[0] != h.data[0]) continue;
      const Z excess = ts[i].second.numerator() - ts[j].second.numerator() * e;
      if (modz(excess, d) != 0 || !a.nodes[x].facts.finite || !a.known_bits(x).integer) continue;
      return DigitPair{i, j, x, excess / d};
    }
  }
  return {};
}
// The terms of a digit pair's sum other than its quotient term, with x in place of its remainder term, each as
// c * term (the R + c2 x of the digit-pair rules of idiv and imod), in term order. O(terms).
inline std::vector<Id> digit_pair_rest(Arena &a, const std::vector<std::pair<Id, Q>> &ts, const DigitPair &pair) {
  std::vector<Id> rest;
  for (size_t i = 0; i < ts.size(); ++i) {
    if (i == pair.quotient) continue;
    rest.push_back(a.mul({a.constant(ts[i].second), i == pair.remainder ? pair.x : ts[i].first}));
  }
  return rest;
}

inline auto Arena::idiv(Id n, Z d) -> Id {
  if (d <= 0)
    throw Unsupported("index divisor must be positive");
  if (d == 1)
    return n;
  if((nodes[n].op=="word_or" || (nodes[n].op=="word_shr" && nodes[n].data[1]==0)) && (d&(d-1))==0) {
    unsigned lo=boost::multiprecision::msb(d);
    unsigned width=nodes[n].data[0].numerator().convert_to<unsigned>();
    return lo>=width?zero:bit_slice(n,lo,width-lo);
  }
  if(nodes[n].op=="idiv") return idiv(nodes[n].args[0],d*nodes[n].data[0].numerator());
  // Rule (high bits of a masked word): a masked word x = constant_bit_mask(z; m, W) lies in
  // [0, 2^W), so floor(x / 2^k) for 0 < k < W is bits [k, W) of x, which Arena::masked_field_slice gives where the
  // mask's bits there are one contiguous run (or none), e.g. the top byte lane W & 0x0F0F0F0F >> 24. Exact. O(1).
  if(nodes[n].op=="constant_bit_mask" && nodes[n].data.size()==2 && (d&(d-1))==0 && nodes[n].data[1].denominator()==1 &&
     Q(boost::multiprecision::msb(d))<nodes[n].data[1]) {
    const unsigned k=boost::multiprecision::msb(d), width=nodes[n].data[1].numerator().convert_to<unsigned>();
    if(auto field=masked_field_slice(n,k,width-k))return *field;
  }
  // Rule (high bits of a bit field): floor(extractbits(x, l, c) / 2^k) = extractbits(x,
  // l + k, c - k) for k < c, and 0 for k >= c. Exact. O(1).
  if(nodes[n].op=="extractbits" && nodes[n].args.size()==1 && nodes[n].data.size()==2 && (d&(d-1))==0 &&
     nodes[n].data[0].denominator()==1 && nodes[n].data[1].denominator()==1 && nodes[n].data[0]>=0 &&
     nodes[n].data[1]>0 && nodes[n].data[0]+nodes[n].data[1]<=Q(256)) {
    const unsigned k=boost::multiprecision::msb(d), lo=nodes[n].data[0].numerator().convert_to<unsigned>(),
                   c=nodes[n].data[1].numerator().convert_to<unsigned>();
    if(k>=c) return zero;
    ++stats["bit_field_high_quotients"];
    return bit_slice(nodes[n].args[0],lo+k,c-k);
  }
  // Rule (quotient of a truncation): for W-bit truncation word(S, W) = S mod 2^W and
  // d = 2^s with 0 < s < W, floor((S mod 2^W) / 2^s) = floor(S / 2^s) mod 2^(W - s) (bits [s, W) of S),
  // e.g. byte j of a packed 32-bit word, (word >> 8j) & 255. Exact. O(1). Only byte-aligned shifts
  // (s a multiple of 8) of words of at most 32 bits: the halves of a 64-bit pointer keep their form for
  // the pointer recombination, and a narrower shift of a truncated word is a bit test that the packed-bit
  // analysis (compute_shifted_bit, packed_predicate_bit) reads through the word shell, which is kept.
  if(nodes[n].op=="word" && nodes[n].args.size()==1 && nodes[n].data.size()==1 && (d&(d-1))==0 &&
     nodes[n].data[0].denominator()==1 && Q(boost::multiprecision::msb(d))<nodes[n].data[0] &&
     boost::multiprecision::msb(d)%8==0 && nodes[n].data[0]<=Q(32)) {
    const unsigned s=boost::multiprecision::msb(d), width=nodes[n].data[0].numerator().convert_to<unsigned>();
    ++stats["truncated_word_quotients"];
    return imod(idiv(nodes[n].args[0],d),pow2(width-s));
  }
  // x = q*(d*m) + r with 0 <= r < d*m gives floor(r/d) = floor(x/d) mod m:
  // the quotient of a residue is the residue of the quotient.
  if(nodes[n].op=="imod" && nodes[n].args.size()==1 && nodes[n].data[0].denominator()==1 &&
     modz(nodes[n].data[0].numerator(),d)==0) {
    const Id x=nodes[n].args[0];const Z m=nodes[n].data[0].numerator()/d;
    return imod(idiv(x,d),m);
  }
  if(nodes[n].op=="readbits" && (d & (d-1))==0) {
    unsigned shift=boost::multiprecision::msb(d);
    unsigned bits=nodes[n].data[0].numerator().convert_to<unsigned>();
    if(shift>=bits) return zero;
    if(shift%8==0 && bits%8==0) return bit_slice(n,shift,bits-shift);
  }
  auto ts = terms(n);
  // Rule (digit pair of a quotient): a sum with terms c1 idiv(x, e) + c2 imod(x, e)
  // (digit_pair: c1 = c2 e + d k) equals R + c2 x + d k idiv(x, e) for the other terms R, and the
  // multiple of d leaves the quotient as k idiv(x, e): floor(n / d) = k idiv(x, e) + floor((R + c2 x) / d)
  // (idiv(x, e) is an integer). E.g. the high word of a 32 x 32-bit product from 16-bit halves,
  // floor((2^16 a floor(x / 2^16) + a (x mod 2^16)) / 2^32) = floor(a x / 2^32). Exact. O(terms^2).
  if (auto pair = digit_pair(*this, ts, d)) {
    std::vector<Id> rest = digit_pair_rest(*this, ts, *pair);
    ++stats["digit_pair_quotients"];
    return add({mul({constant(Q(pair->k)), ts[pair->quotient].first}), idiv(add(std::move(rest)), d)});
  }
  Z g = common_factor(ts, d);
  if (g > 1) {
    std::vector<Id> rs;
    for (auto &[t, c] : ts)
      rs.push_back(mul({constant(c / Q(g)), t}));
    return idiv(add(rs), d / g);
  }
  // Rule (quotient of a bounded low digit): n = a*X + R with a > 1 dividing d = a*m, X the integer
  // sum of the terms whose coefficients a divides (divided by a), and R the integer rest with bounds
  // in [0, a): a*X <= n < a*(X + 1), so floor(n / d) = floor(X / m) (a record coordinate scaled
  // by a plus a lane inside the record, divided by m records). a is tried for each coefficient
  // magnitude that divides d, largest first. Exact. O(terms^2).
  if (auto digits = low_digit_split(*this, ts, d)) {
    ++stats["bounded_low_digit_quotients"];
    return idiv(digits->high, d / digits->scale);
  }
  // Rule (quotient of an offset multiple): floor((a*x + c0) / (a*m)) = floor(x / m) for one integer
  // term x with integer coefficient a dividing d, and an integer offset 0 < c0 < a: x + c0/a lies in
  // (x, x + 1). (A record field's byte address, record * size + field, divided by a block of whole
  // records.) Exact. O(1).
  if (ts.size() == 2) {
    Z a_common = 0; Q offset(0); bool eligible = true;
    for (auto &[t, c] : ts) {
      if (c.denominator() != 1) { eligible = false; break; }
      if (t == one) { offset += c; continue; }
      if (a_common != 0 || !nodes[t].facts.finite || !known_bits(t).integer) { eligible = false; break; }
      a_common = boost::multiprecision::abs(c.numerator());
    }
    if (eligible && a_common > 1 && modz(d, a_common) == 0 && offset > 0 && offset < Q(a_common)) {
      std::vector<Id> ys;
      for (auto &[t, c] : ts) if (t != one) ys.push_back(mul({constant(c / Q(a_common)), t}));
      ++stats["offset_multiple_quotients"];
      return idiv(add(std::move(ys)), d / a_common);
    }
  }
  std::vector<Id> qs, rs;
  for (auto &[t, c] : ts) {
    if (c.denominator() != 1)
      return intern("idiv", {n}, {Q(d)}, "", {true, false, false});
    Z q = floorz(c.numerator(), d), r = modz(c.numerator(), d);
    if (q != 0)
      qs.push_back(mul({constant(Q(q)), t}));
    if (r != 0)
      rs.push_back(mul({constant(Q(r)), t}));
  }
  Id r = add(rs);
  auto b = nodes[r].bounds;
  if (b && floorq(b->first / Q(d)) == floorq(b->second / Q(d))) {
    qs.push_back(constant(Q(floorq(b->first / Q(d)))));
    return add(qs);
  }
  // Packed decoding often contains (d-small)*bit. A centered remainder
  // exposes its carry without enumerating bit values. Try only short affine
  // sums and prove the remaining quotient is constant from exact bounds.
  if(ts.size()<=8) {
    Q low(0), high(0);bool bounded=true,changed=false;
    for(const auto &[term,coefficient]:ts) {
      Z rem=modz(coefficient.numerator(),d);
      if(rem>d/2) {rem-=d;changed=true;}
      if(rem==0)continue;
      auto range=nodes[term].bounds;
      if(!range || !nodes[term].facts.finite) {bounded=false;break;}
      Q l=Q(rem)*range->first,h=Q(rem)*range->second;
      low+=std::min(l,h);high+=std::max(l,h);
    }
    if(changed && bounded && floorq(low/Q(d))==floorq(high/Q(d))) {
      std::vector<Id> centered{constant(Q(floorq(low/Q(d))))};
      for(const auto &[term,coefficient]:ts) {
        Z rem=modz(coefficient.numerator(),d);if(rem>d/2)rem-=d;
        Z quotient=(coefficient.numerator()-rem)/d;
        if(quotient!=0)centered.push_back(mul({constant(Q(quotient)),term}));
      }
      ++stats["bounded_centered_quotients"];
      return add(centered);
    }
  }
  // Rule (nested quotient): floor((A + floor(B / m)) / d) = floor((m A + B) / (m d)) for
  // an integer A and integers m, d > 0: A + floor(B / m) = floor((m A + B) / m), and floor(floor(y) / d)
  // = floor(y / d). Applied to the remainder sum r when exactly one of its terms is a quotient with
  // coefficient 1 and every other term is an integer other than a Select, e.g. (u + (t >> 16)) >> 16 is
  // (2^16 u + t) >> 32. A Select term (a case value such as the ceiling offset [B mod a != 0]) keeps the
  // nested form, which the nested-ceiling rule of Arena::add reads. Each application
  // removes one quotient level. Exact. O(terms).
  {
    const auto rt = terms(r);
    size_t at = rt.size(), quotients = 0;
    for (size_t i = 0; i < rt.size(); ++i) {
      const auto &u = nodes[rt[i].first];
      if (rt[i].second == 1 && u.op == "idiv" && u.args.size() == 1 && u.data.size() == 1 &&
          u.data[0].denominator() == 1 && u.data[0] > 1) {
        at = i;
        ++quotients;
      }
    }
    bool integral = quotients == 1;
    for (size_t i = 0; integral && i < rt.size(); ++i)
      if (i != at)
        integral = rt[i].second.denominator() == 1 && nodes[rt[i].first].op != "select" &&
                   (rt[i].first == one || (nodes[rt[i].first].facts.finite && known_bits(rt[i].first).integer));
    if (integral) {
      const auto &inner = nodes[rt[at].first];
      const Z m = inner.data[0].numerator();
      std::vector<Id> xs{inner.args[0]};
      for (size_t i = 0; i < rt.size(); ++i)
        if (i != at) xs.push_back(mul({constant(rt[i].second * Q(m)), rt[i].first}));
      ++stats["nested_quotients"];
      qs.push_back(idiv(add(std::move(xs)), m * d));
      return add(qs);
    }
  }
  Bounds bound;
  if (b)
    bound =
        std::pair(Q(floorq(b->first / Q(d))), Q(floorq(b->second / Q(d))));
  qs.push_back(intern("idiv", {r}, {Q(d)}, "", {true, false, false}, bound));
  return add(qs);
}

// A finite integer proved >= 1: by its bounds, or by its positive fact (an integer > 0 is >= 1). O(1).
inline auto Arena::proved_positive_integer(Id y) -> bool {
  if (!nodes[y].facts.finite || !known_bits(y).integer) return false;
  if (nodes[y].bounds) return nodes[y].bounds->first >= 1;
  return nodes[y].facts.pos;
}

// Rule (floor quotient by a symbolic positive divisor): floor(x / y) for finite integers x and y
// with y proved >= 1 (proved_positive_integer). A divisor that is a constant is the constant-divisor quotient (Arena::idiv), so
// the two spellings of one quotient are one node. The node is an opaque finite integer for the scalar engine; its
// bounds come from the operands' bounds: floor(x / y) is nondecreasing in x, and in y it is nonincreasing for
// x >= 0 and nondecreasing for x < 0, so over a box of (x, y) its extremes are at the corners. Refused
// (Unsupported) when y is not proved >= 1, or either operand is not a finite integer: never a guess. Exact. O(1).
inline auto Arena::floor_quotient(Id x, Id y) -> Id {
  if (!nodes[x].facts.finite || !nodes[y].facts.finite || !known_bits(x).integer || !known_bits(y).integer)
    throw Unsupported("symbolic integer quotient requires finite integer operands");
  if (!proved_positive_integer(y))
    throw Unsupported("symbolic integer divisor not proved positive");
  if (auto c = value(y)) {
    if (c->denominator() != 1) throw Unsupported("symbolic integer divisor is not an integer");
    return idiv(x, c->numerator());
  }
  if (auto c = value(x); c && *c == 0) return zero;
  ++stats["symbolic_floor_quotients"];
  // Bounds over the box of (x, y); a divisor proved positive by its fact alone ranges over [1, infinity), where
  // floor(x / y) tends to 0 for x >= 0 and to -1 for x < 0.
  Bounds b;
  if (const Bounds dividend = nodes[x].bounds) {
    const auto q = [](const Q &n, const Q &d) { return Q(floorq(n / d)); };
    const Q y_lo = nodes[y].bounds ? nodes[y].bounds->first : Q(1);
    const Q far_lo = nodes[y].bounds ? q(dividend->first, nodes[y].bounds->second) : Q(dividend->first >= 0 ? 0 : -1);
    const Q far_hi = nodes[y].bounds ? q(dividend->second, nodes[y].bounds->second) : Q(dividend->second >= 0 ? 0 : -1);
    b = std::pair(std::min(q(dividend->first, y_lo), far_lo), std::max(q(dividend->second, y_lo), far_hi));
  }
  const bool nn = nodes[x].facts.nn || (nodes[x].bounds && nodes[x].bounds->first >= 0);
  return intern("floor_quotient", {x, y}, {}, "", {true, b && b->first > 0, nn || (b && b->first >= 0)}, b);
}

inline auto Arena::imod(Id n, Z d) -> Id {
  if (d <= 0)
    throw Unsupported("index modulus must be positive");
  if((nodes[n].op=="word_shr" || nodes[n].op=="word_or") && (d&(d-1))==0)
    return bit_slice(n,0,boost::multiprecision::msb(d));
  if(nodes[n].op=="imod" && modz(nodes[n].data[0].numerator(),d)==0)
    return imod(nodes[n].args[0],d);
  // Rule (window of a masked word): for a masked word x = constant_bit_mask(z; m, W) and
  // 0 <= k, w with k + w <= W, x mod 2^w is bits [0, w) of x and floor(x / 2^k) mod 2^w is bits [k, k + w) of x;
  // Arena::masked_field_slice gives them where the mask's bits there are one contiguous run (or none), e.g. byte lane j
  // of W & 0x0F0F0F0F read as (masked >> 8j) & 255. Exact. O(1).
  if((d&(d-1))==0 && d>1) {
    const unsigned w=boost::multiprecision::msb(d);
    Id masked=n;unsigned k=0;
    if(nodes[n].op=="idiv" && nodes[n].args.size()==1 && nodes[n].data.size()==1 && nodes[n].data[0].denominator()==1 &&
       nodes[n].data[0]>1 && (nodes[n].data[0].numerator()&(nodes[n].data[0].numerator()-1))==0) {
      masked=nodes[n].args[0];k=boost::multiprecision::msb(nodes[n].data[0].numerator());
    }
    if(nodes[masked].op=="constant_bit_mask" && nodes[masked].data.size()==2 && Q(k)+Q(w)<=nodes[masked].data[1])
      if(auto field=masked_field_slice(masked,k,w))return *field;
  }
  // Rule (low bits of a bit field): extractbits(x, l, c) mod 2^k = extractbits(x, l,
  // min(k, c)) (the low k bits of the field are bits [l, l + k) of x). Exact. O(1).
  if(nodes[n].op=="extractbits" && nodes[n].args.size()==1 && nodes[n].data.size()==2 && (d&(d-1))==0 &&
     nodes[n].data[0].denominator()==1 && nodes[n].data[1].denominator()==1 && nodes[n].data[0]>=0 &&
     nodes[n].data[1]>0 && nodes[n].data[0]+nodes[n].data[1]<=Q(256)) {
    const unsigned k=boost::multiprecision::msb(d), lo=nodes[n].data[0].numerator().convert_to<unsigned>(),
                   c=nodes[n].data[1].numerator().convert_to<unsigned>();
    if(k>=c) return n;
    ++stats["bit_field_low_remainders"];
    return bit_slice(nodes[n].args[0],lo,k);
  }
  if(nodes[n].op=="readbits" && (d & (d-1))==0) {
    unsigned count=boost::multiprecision::msb(d);
    unsigned bits=nodes[n].data[0].numerator().convert_to<unsigned>();
    if(count>=bits) return n;
    if(count>0 && count%8==0 && bits%8==0) return bit_slice(n,0,count);
    // The low field of fewer than 8 bits is the same bit slice (n mod 2^count = bits [0, count) of n),
    // so `byte & 15` and an extracted low nibble are one node. Exact. O(1).
    if(count>0 && count<8 && bits%8==0) {++stats["sub_byte_low_field_remainders"];return bit_slice(n,0,count);}
  }
  if (nodes[n].op == "word" && modz(pow2(nodes[n].data[0].numerator().convert_to<unsigned>()), d) == 0)
    return imod(nodes[n].args[0], d);
  auto ts = terms(n);
  // A term c imod(a, d') with integer c and c d' a multiple of d is congruent to c a modulo d
  // (imod(a, d') = a - d' q for an integer q, and c d' q is a multiple of d), so
  // imod(... + c imod(a, d') + ..., d) is imod(... + c a + ..., d). This covers d' a multiple of d
  // and also the scaled remainder, e.g. 2^16 (u mod 2^16) modulo 2^32
  // (the low word of a product from 16-bit halves). Exact for integer operands. O(terms).
  const auto scaled_remainder = [&](const std::pair<Id, Q> &term) {
    const auto &m = nodes[term.first];
    return term.second.denominator() == 1 && m.op == "imod" && m.args.size() == 1 && m.data.size() == 1 &&
           m.data[0].denominator() == 1 && modz(term.second.numerator() * m.data[0].numerator(), d) == 0;
  };
  if (std::any_of(ts.begin(), ts.end(), scaled_remainder)) {
    std::vector<Id> rs;
    for (const auto &term : ts) {
      const Id operand = scaled_remainder(term) ? nodes[term.first].args[0] : term.first;
      if (scaled_remainder(term) && modz(nodes[term.first].data[0].numerator(), d) != 0)
        ++stats["scaled_remainder_terms"];
      rs.push_back(mul({constant(term.second), operand}));
    }
    ++stats["nested_remainder_terms"];
    return imod(add(rs), d);
  }
  // Rule (digit pair of a remainder): terms c1 idiv(x, e) + c2 imod(x, e) with
  // c1 = c2 e + d k (digit_pair) are c2 x + d k idiv(x, e), congruent to c2 x modulo d. So the low
  // word ((u mod 2^16) 2^16 + t) mod 2^32 of a * x from 16-bit halves is a x mod 2^32. Exact. O(terms^2).
  if (auto pair = digit_pair(*this, ts, d)) {
    std::vector<Id> rest = digit_pair_rest(*this, ts, *pair);
    ++stats["digit_pair_remainders"];
    return imod(add(std::move(rest)), d);
  }
  Z g = common_factor(ts, d);
  if (g > 1) {
    std::vector<Id> rs;
    for (auto &[t, c] : ts)
      rs.push_back(mul({constant(c / Q(g)), t}));
    if (d / g == 1)
      return zero;
    return mul({constant(Q(g)), imod(add(rs), d / g)});
  }
  // Rule (remainder of a bounded low digit): for n = a*X + R as in idiv (low_digit_split) and
  // d = a*m, n - d*floor(n / d) = a*(X - m*floor(X / m)) + R = a*imod(X, m) + R. Exact. O(terms^2).
  if (auto digits = low_digit_split(*this, ts, d)) {
    ++stats["bounded_low_digit_remainders"];
    return add({mul({constant(Q(digits->scale)), imod(digits->high, d / digits->scale)}), digits->low});
  }
  Id q = idiv(n, d);
  if (nodes[q].op != "idiv" && nodes[q].op != "add")
    return sub(n, mul({constant(Q(d)), q}));
  std::vector<Id> rs;
  bool reduced = false;
  for (auto &[t, c] : ts) {
    if (c.denominator() != 1)
      return intern("imod", {n}, {Q(d)}, "", {true, false, true},
                    std::pair(Q(0), Q(d - 1)));
    Z rem = modz(c.numerator(), d);
    reduced = reduced || Q(rem) != c;
    if (rem != 0)
      rs.push_back(mul({constant(Q(rem)), t}));
  }
  Id r = add(rs);
  auto b = nodes[r].bounds;
  if (b && floorq(b->first / Q(d)) == floorq(b->second / Q(d)))
    return sub(r, constant(Q(floorq(b->first / Q(d)) * d)));
  // Rule (remainder of a 0/1 value past the modulus): r = (d - 1) + x with x a 0/1 integer (finite,
  // bounds [0, 1], integer bits) is d - 1 at x = 0 and d = 0 (mod d) at x = 1, so imod(r, d) is
  // (d - 1)(1 - x). Exact for every value x takes (a parity test imod(1 + P, 2) of a 0/1 product P is
  // 1 - P). O(terms).
  if (const auto rt = terms(r); rt.size() == 2) {
    for (size_t i = 0; i < 2; ++i) {
      const auto &[x, cx] = rt[1 - i];
      const auto &[u, cu] = rt[i];
      const auto &xn = nodes[x];
      if (u == one && cu == Q(d - 1) && cx == 1 && xn.facts.finite && xn.bounds && xn.bounds->first == 0 &&
          xn.bounds->second == 1 && known_bits(x).integer) {
        ++stats["zero_one_remainder_terms"];
        return mul({constant(Q(d - 1)), sub(one, x)});
      }
    }
  }
  // Coefficient reduction can expose a word beneath an aligned constant.
  // Only peel it when truncation preserves this modulus; never wrap addresses.
  if (r != n && nodes[r].op == "word" &&
      modz(pow2(nodes[r].data[0].numerator().convert_to<unsigned>()), d) == 0)
    return imod(nodes[r].args[0], d);
  // Rule (reduced residue): r is n with every integer coefficient reduced
  // modulo d (r = n (mod d)), so imod(n, d) = imod(r, d), and r takes the same rules as a remainder built
  // from r directly (a bounded low digit needs the reduced constant: imod(33 + 2x, 32) is
  // imod(1 + 2x, 32) = 2 imod(x, 16) + 1). The canonical form of imod(n, d) thus does not depend on the
  // unreduced coefficients, e.g. after the scaled-remainder rule replaced 2 imod(x, 16) by 2x inside a
  // remainder by 32. Only when a coefficient changed: r's coefficients lie in [0, d), so the second call
  // does not come back here. Exact. O(terms) once more.
  if (reduced && r != n) {
    ++stats["reduced_residue_remainders"];
    return imod(r, d);
  }
  return intern("imod", {r}, {Q(d)}, "", {true, false, true},
                std::pair(Q(0), Q(d - 1)));
}

inline auto Arena::read(std::string alloc, std::vector<Id> coords, std::string type,
        Bounds b) -> Id {
  bool finite = type.starts_with("real") || bool(b);
  return intern("read", coords, {}, alloc + "\n" + type,
                {finite, b && b->first > 0, b && b->first >= 0}, b);
}

} // namespace rg
