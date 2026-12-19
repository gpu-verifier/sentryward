#pragma once
#include "core.hpp"

namespace rg {

inline auto Arena::var(std::string key, Q lo, Q hi) -> Id {
  // Integer index variable, used by family coordinates and Fold binders.
  // Native callers must use read/atom for symbolic real-valued inputs.
  return intern("var", {}, {lo, hi}, std::move(key), {true, lo > 0, lo >= 0},
                std::pair(lo, hi));
}

inline auto Arena::terms(Id n) -> std::vector<std::pair<Id, Q>> {
  const auto &x = nodes[n];
  if (x.op == "const")
    return {{one, x.data[0]}};
  if (x.op == "add") {
    std::vector<std::pair<Id, Q>> r;
    r.reserve(x.args.size());
    for (size_t i = 0; i < x.args.size(); ++i)
      r.emplace_back(x.args[i], x.data[i]);
    return r;
  }
  if (x.op == "mul" && x.data[0] != 1)
    return {{mul(x.args), x.data[0]}};
  return {{n, Q(1)}};
}

inline auto Arena::add(std::vector<Id> xs) -> Id { return add_terms(std::move(xs), {}); }

// The sum of scale * coefficients[j] * args[j]: exactly add() of the products mul({constant(scale * coefficients[j]),
// args[j]}). For a finite typed read x, mul({constant(c), x}) is zero for c = 0 (dropped by
// add), x for c = 1, and otherwise the product node mul[c](x), whose one sum term is (x, c) (terms(); indicator_term
// leaves a read alone); so the term (x, c) is passed to add_terms directly instead of interning the product (and the
// constant) first and taking it apart again. Any other operand goes through mul. When some operand is not
// finite, every operand goes through mul and add (add then keeps or refuses the products). Same sum node
// and counters (plus direct_sum_read_terms); only the product nodes mul[c](x) of reads are not interned here.
// O(args) plus add_terms.
inline auto Arena::add_scaled(const std::vector<Id> &args, const std::vector<Q> &coefficients, const Q &scale) -> Id {
  const bool finite = std::all_of(args.begin(), args.end(), [&](Id x) { return nodes[x].facts.finite; });
  std::vector<Id> xs;
  std::vector<std::pair<Id, Q>> direct;
  for (size_t j = 0; j < args.size(); ++j) {
    Q c = scale == 1 ? coefficients[j] : scale * coefficients[j];
    const Id x = args[j];
    if (finite && nodes[x].op == "read") {
      if (c != 0) direct.emplace_back(x, std::move(c));
      ++stats["direct_sum_read_terms"];
    } else
      xs.push_back(mul({constant(c), x}));
  }
  if (direct.empty()) return add(std::move(xs));
  return add_terms(std::move(xs), std::move(direct));
}

// The nesting depth of remainder_normal_forms and nested_ceiling_quotients (one variable for both): sums the
// imod() and idiv() calls of those rules build themselves skip both rules (no recursion).
inline thread_local unsigned remainder_form_depth = 0;
struct RemainderFormDepth {
  RemainderFormDepth() { ++remainder_form_depth; }
  ~RemainderFormDepth() { --remainder_form_depth; }
  RemainderFormDepth(const RemainderFormDepth &) = delete;
  RemainderFormDepth &operator=(const RemainderFormDepth &) = delete;
};

// Rules (remainder normal forms). For an integer x (any sign) and an integer d > 1, idiv(x, d) is
// floor(x / d) and imod(x, d) = x - d * floor(x / d), in [0, d). Over the terms of this sum:
//  (i)   c * x - c * d * idiv(x, d) = c * imod(x, d), when every term t of x (coefficient k) appears
//        here with coefficient c * k;
//  (ii)  c * y - c * m * idiv(x, a * m) = c * imod(y, m) for a term y = idiv(x, a), a > 1, m > 1:
//        floor(floor(x / a) / m) = floor(x / (a * m));
//  (iii) k * imod(x, a) + k * a * imod(idiv(x, a), m) = k * imod(x, a * m): x mod (a m) =
//        a * (floor(x / a) mod m) + (x mod a), the two low digits of x in radix (a, m).
// recombine_remainders (c * imod(x, d) + c * d * idiv(x, d) = c * x) is their converse, so a
// sum never holds both forms. Each rewrite replaces terms by an equal value: exact. Only sums
// with an idiv/imod term look further; then O(rounds * (idiv terms^2 + terms of their operands))
// map lookups. imod() may build sums itself; those nested sums skip these rules (no recursion).
inline auto Arena::remainder_normal_forms(std::map<Id, Q> &ts) -> void {
  if (remainder_form_depth == 0 &&
      std::any_of(ts.begin(), ts.end(), [&](const auto &term) {
        return term.second != 0 && (nodes[term.first].op == "idiv" || nodes[term.first].op == "imod"); })) {
    const RemainderFormDepth depth;
    const auto integral = [&](Id x) { return nodes[x].facts.finite && known_bits(x).integer; };
    const Q unit(1);
    // The terms of x without interning (a scaled product's unit product must already exist).
    std::vector<std::pair<Id, Q>> operand_terms;
    const auto read_terms = [&](Id x) -> bool {
      operand_terms.clear();
      const auto &n = nodes[x];
      if (n.op == "const") operand_terms.emplace_back(one, n.data[0]);
      else if (n.op == "add" && n.args.size() == n.data.size())
        for (size_t i = 0; i < n.args.size(); ++i) operand_terms.emplace_back(n.args[i], n.data[i]);
      else if (n.op == "mul" && n.data.size() == 1 && n.data[0] != 1) {
        if (n.args.size() == 1) operand_terms.emplace_back(n.args[0], n.data[0]);
        else if (auto base = find_node("mul", n.args, std::span<const Q>(&unit, 1))) operand_terms.emplace_back(*base, n.data[0]);
        else return false;
      } else operand_terms.emplace_back(x, unit);
      return true;
    };
    const auto coefficient = [&](Id t) -> Q { auto it = ts.find(t); return it == ts.end() ? Q(0) : it->second; };
    const auto add_value = [&](Id v, const Q &c) { for (const auto &[t, k] : terms(v)) ts[t] += c * k; };
    const auto positive_integer = [](const Q &q) { return q.denominator() == 1 && q > 1; };
    bool changed = true;
    for (unsigned round = 0; changed && round < 4; ++round) {
      changed = false;
      std::vector<Id> quotients, remainders;
      for (const auto &[n, c] : ts) {
        if (c == 0) continue;
        const auto &x = nodes[n];
        if (x.args.size() != 1 || x.data.size() != 1 || !positive_integer(x.data[0])) continue;
        if (x.op == "idiv") quotients.push_back(n);
        else if (x.op == "imod") remainders.push_back(n);
      }
      // Quotients of one operand, for rule (ii): O(quotients log quotients) to group.
      std::map<Id, std::vector<Id>> by_operand;
      for (Id n : quotients) by_operand[nodes[n].args[0]].push_back(n);
      for (Id n : quotients) {
        const Q e = coefficient(n);
        if (e == 0) continue;
        const Id x = nodes[n].args[0];
        const Z d = nodes[n].data[0].numerator();
        const Q c = -e / Q(d);
        if (read_terms(x) && std::all_of(operand_terms.begin(), operand_terms.end(), [&](const auto &t) {
              return coefficient(t.first) == c * t.second; }) && integral(x)) {
          const auto taken = operand_terms;
          for (const auto &[t, k] : taken) ts[t] -= c * k;
          ts[n] = 0;
          add_value(imod(x, d), c);
          ++stats["remainder_form_quotient_differences"];
          changed = true;
          continue;
        }
        for (Id y : by_operand[x]) {
          if (y == n) continue;
          const Z a = nodes[y].data[0].numerator();
          if (a >= d || modz(d, a) != 0) continue;
          const Z m = d / a;
          const Q cy = -e / Q(m);
          if (coefficient(y) != cy || !integral(x)) continue;
          ts[y] -= cy;
          ts[n] = 0;
          add_value(imod(y, m), cy);
          ++stats["remainder_form_nested_quotients"];
          changed = true;
          break;
        }
      }
      for (Id p : remainders) {
        const Q kp = coefficient(p);
        if (kp == 0) continue;
        const Id z = nodes[p].args[0];
        const auto &inner = nodes[z];
        if (inner.op != "idiv" || inner.args.size() != 1 || inner.data.size() != 1 || !positive_integer(inner.data[0]))
          continue;
        const Id x = inner.args[0];
        const Z a = inner.data[0].numerator(), m = nodes[p].data[0].numerator();
        const Q k = kp / Q(a);
        const Q a_q(a);
        const auto low = find_node("imod", std::span<const Id>(&x, 1), std::span<const Q>(&a_q, 1));
        if (!low || coefficient(*low) != k || !integral(x)) continue;
        ts[p] = 0;
        ts[*low] = 0;
        add_value(imod(x, a * m), k);
        ++stats["remainder_form_radix_digits"];
        changed = true;
      }
    }
  }
}

// Rule (nested ceiling): write ceil(x / d) for an integer x and an integer d > 1 as
// idiv(x, d) + select([imod(x, d) == 0], 0, 1) (a Select that exists already; never interned here).
// For an integer B and a, m > 1, ceil(ceil(B / a) / m) = ceil(B / (a m)) (ceil(ceil(y) / m) =
// ceil(y / m) for real y and integer m > 0). So c * idiv(X, m) + c * select([imod(X, m) == 0], 0, 1)
// with X = idiv(B, a) + select([imod(B, a) == 0], 0, 1) is c * ceil(B / (a m)) in the same form
// (e.g. cvt.rp ue8m0 rounds an f32 pattern up to bf16, ceil(bits / 2^16), and then its exponent up,
// ceil(. / 2^7), which is ceil(bits / 2^23)). Exact. Runs only for sums with an idiv term;
// O(idiv terms) node lookups.
inline auto Arena::nested_ceiling_quotients(std::map<Id, Q> &ts) -> void {
  if (remainder_form_depth == 0 &&
      std::any_of(ts.begin(), ts.end(), [&](const auto &term) { return term.second != 0 && nodes[term.first].op == "idiv"; })) {
    const RemainderFormDepth depth;
    const auto ceiling_select = [&](Id x, const Q &d) -> std::optional<Id> {
      const auto r = find_node("imod", std::span<const Id>(&x, 1), std::span<const Q>(&d, 1));
      if (!r) return {};
      const std::array<Id, 2> tested{*r, zero};
      const auto c = find_node("compare", tested, {}, "eq");
      if (!c) return {};
      const std::array<Id, 3> arms{*c, zero, one};
      return find_node("select", arms);
    };
    const auto quotient = [&](Id t) {
      const auto &n = nodes[t];
      return n.op == "idiv" && n.args.size() == 1 && n.data.size() == 1 && n.data[0].denominator() == 1 && n.data[0] > 1;
    };
    std::vector<Id> quotients;
    for (const auto &[n, c] : ts) if (c != 0 && quotient(n)) quotients.push_back(n);
    for (Id t : quotients) {
      const auto found = ts.find(t);
      if (found == ts.end() || found->second == 0) continue;
      const Q c = found->second;
      const Id x = nodes[t].args[0];
      const Q m = nodes[t].data[0];
      const auto outer = ceiling_select(x, m);
      if (!outer || !ts.contains(*outer) || ts[*outer] != c) continue;
      const auto &xn = nodes[x];
      if (xn.op != "add" || xn.args.size() != 2 || xn.data.size() != 2 || xn.data[0] != 1 || xn.data[1] != 1) continue;
      for (size_t i = 0; i < 2; ++i) {
        const Id inner = xn.args[i];
        if (!quotient(inner)) continue;
        const Id b = nodes[inner].args[0];
        const Q a = nodes[inner].data[0];
        if (ceiling_select(b, a) != xn.args[1 - i] || !nodes[b].facts.finite || !known_bits(b).integer) continue;
        const Z combined = a.numerator() * m.numerator();
        ts[t] -= c;
        ts[*outer] -= c;
        for (const Id v : {idiv(b, combined), select(compare("eq", imod(b, combined), zero), zero, one, true)})
          for (const auto &[term, k] : terms(v)) ts[term] += c * k;
        ++stats["nested_ceiling_quotients"];
        break;
      }
    }
  }
}

// Rule (adjacent bit fields): for fields of one source x, extractbits(x, l, n1) =
// floor(x / 2^l) mod 2^n1, and c * extractbits(x, l, n1) + c * 2^n1 * extractbits(x, l + n1, n2) =
// c * extractbits(x, l, n1 + n2) (the two low digits of floor(x / 2^l) in radix 2^n1, 2^n2). Runs of
// single-bit terms (the bits of a mask, b0 + 2 b1 + 4 b2 + 8 b3) become one field. Exact. A run merges
// when all its fields are single bits, or when it starts at coefficient +-1 (a value assembled at bit 0,
// possibly from partial sums already merged). Wider fields placed higher in a word stay apart, since a
// float built from bit fields (sign, exponent, mantissa: bit_field_float) is read field by field. Only
// sums with at least two extractbits terms look further; O(terms log terms).
inline auto Arena::merge_adjacent_bit_fields(std::map<Id, Q> &ts) -> void {
  struct Field { Id source; unsigned lo, count; Id term; Q c; };
  std::vector<Field> fields;
  for (const auto &[t, c] : ts) {
    const auto &x = nodes[t];
    if (c == 0 || x.op != "extractbits" || x.args.size() != 1 || x.data.size() != 2 || x.data[0].denominator() != 1 ||
        x.data[1].denominator() != 1 || x.data[0] < 0 || x.data[1] <= 0 || x.data[0] + x.data[1] > Q(256))
      continue;
    fields.push_back({x.args[0], x.data[0].numerator().convert_to<unsigned>(), x.data[1].numerator().convert_to<unsigned>(), t, c});
  }
  if (fields.size() >= 2) {
    std::sort(fields.begin(), fields.end(), [](const Field &p, const Field &q) {
      return std::tie(p.source, p.lo) < std::tie(q.source, q.lo); });
    for (size_t i = 0; i < fields.size();) {
      size_t j = i + 1;
      unsigned count = fields[i].count;
      bool single = fields[i].count == 1;
      while (j < fields.size() && fields[j].source == fields[i].source && fields[j].lo == fields[i].lo + count &&
             fields[j].c == fields[i].c * Q(pow2(count)) &&
             count + fields[j].count <= 256 && fields[j].term != fields[i].term) {
        single = single && fields[j].count == 1;
        count += fields[j].count;
        ++j;
      }
      if (j > i + 1 && (single || fields[i].c == 1 || fields[i].c == -1)) {
        for (size_t k = i; k < j; ++k) ts[fields[k].term] -= fields[k].c;
        for (const auto &[term, k] : terms(bit_slice(fields[i].source, fields[i].lo, count))) ts[term] += fields[i].c * k;
        ++stats["adjacent_bit_field_merges"];
      }
      i = j;
    }
  }
}

// Rule (remainder recombination), the converse of the remainder normal forms' rule (i): c * imod(x, d) + c * d *
// idiv(x, d) = c * x. Exact. O(terms) node lookups.
inline auto Arena::recombine_remainders(std::map<Id, Q> &ts) -> void {
  std::vector<Id> keys;
  for (auto &[n, c] : ts)
    if (c != 0)
      keys.push_back(n);
  for (Id n : keys) {
    const auto &x = nodes[n];
    auto it = ts.find(n);
    if (x.op != "imod" || it == ts.end() || it->second == 0)
      continue;
    auto d = find_node("idiv", x.args, x.data);
    if (d && ts.contains(*d) && ts[*d] == it->second * x.data[0]) {
      Q c = it->second;
      ts.erase(n);
      ts.erase(*d);
      for (const auto &[t, k] : terms(x.args[0]))
        ts[t] += c * k;
    }
  }
}

// add() of xs and of the direct (finite read, nonzero coefficient) terms add_scaled passes (each the one term of a
// product it did not build). The terms are collected in a vector, stably ordered by node id (each id's
// coefficients are summed in input order) and merged: the same (id, coefficient) entries as the std::map the
// remainder, ceiling and bit-field rules read. Those rules only act on idiv, imod and extractbits terms; when a
// merged sum has none, the sum node is built from the merged entries directly (the map's iteration order is id
// order, the same). Otherwise the map is built from the merged entries and the rules run on it.
// O(terms log terms) with no per-term heap node.
inline auto Arena::add_terms(std::vector<Id> xs, std::vector<std::pair<Id, Q>> direct) -> Id {
  xs.erase(std::remove(xs.begin(), xs.end(), zero), xs.end());
  if (direct.empty()) {
    if (xs.empty())
      return zero;
    if (xs.size() == 1)
      return xs[0];
  } else if (xs.empty() && direct.size() == 1) {
    // add() of the one product: that product, mul({constant(c), x}).
    return mul({constant(direct[0].second), direct[0].first});
  }
  std::set<int> inf;
  bool all = true;
  for (Id i : xs) {
    auto &n = nodes[i];
    if (n.op == "infinity")
      inf.insert(n.data[0].numerator().convert_to<int>());
    else if (!n.facts.finite)
      all = false;
  }
  if (inf.size() > 1)
    return intern("undefined", {}, {}, "opposite infinities");
  if (!inf.empty() && all)
    return infinity(*inf.begin());
  bool finite_or_neginf = std::all_of(xs.begin(), xs.end(), [&](Id i) {
    return nodes[i].facts.finite_or_negative_infinity();
  });
  for (Id i : xs)
    if (!nodes[i].facts.finite)
      return intern("add_raw", xs, std::vector<Q>(xs.size(), Q(1)), "",
                    {false,false,false,finite_or_neginf});
  std::vector<std::pair<Id, Q>> collected;
  const auto visit = [&](Id n, const Q &c) {
    // Rule (canonical indicator of a sum term; indicator_term). Exact.
    if (const auto indicator = indicator_term(n)) {
      collected.emplace_back(indicator->first, c * indicator->second);
      ++stats["indicator_sum_terms"];
    } else collected.emplace_back(n, c);
    ++counter(Hot::add_term_visits);
    check();
  };
  for (Id i : xs) {
    const auto &x = nodes[i];
    // terms() of a sum is its (argument, coefficient) pairs: read in place, without the copy.
    if (x.op == "add")
      for (size_t k = 0; k < x.args.size(); ++k) visit(x.args[k], x.data[k]);
    else
      for (const auto &[n, c] : terms(i)) visit(n, c);
  }
  for (const auto &[n, c] : direct) {
    collected.emplace_back(n, c);
    ++counter(Hot::add_term_visits);
    check();
  }
  std::vector<uint32_t> order(collected.size());
  std::iota(order.begin(), order.end(), uint32_t(0));
  std::stable_sort(order.begin(), order.end(), [&](uint32_t p, uint32_t q) { return collected[p].first < collected[q].first; });
  std::vector<std::pair<Id, Q>> merged;
  merged.reserve(order.size());
  for (uint32_t k : order) {
    if (!merged.empty() && merged.back().first == collected[k].first) merged.back().second += collected[k].second;
    else merged.push_back(std::move(collected[k]));
  }
  collected.clear();
  const bool rule_terms = std::any_of(merged.begin(), merged.end(), [&](const auto &term) {
    if (term.second == 0) return false;
    const auto &op = nodes[term.first].op;
    return op == "idiv" || op == "imod" || op == "extractbits";
  });
  if (!rule_terms) {
    std::vector<Id> as;
    std::vector<Q> ds;
    for (auto &[n, c] : merged)
      if (c != 0) {
        as.push_back(n);
        ds.push_back(std::move(c));
      }
    if (as.empty())
      return zero;
    if (as.size() == 1)
      return mul({constant(ds[0]), as[0]});
    return add_node(std::move(as), std::move(ds));
  }
  std::map<Id, Q> ts(std::make_move_iterator(merged.begin()), std::make_move_iterator(merged.end()));
  merged.clear();
  remainder_normal_forms(ts);
  nested_ceiling_quotients(ts);
  merge_adjacent_bit_fields(ts);
  // The converse of rule (i): c * imod(x, d) + c * d * idiv(x, d) = c * x.
  recombine_remainders(ts);
  for (auto it = ts.begin(); it != ts.end();)
    if (it->second == 0)
      it = ts.erase(it);
    else
      ++it;
  if (ts.empty())
    return zero;
  if (ts.size() == 1)
    return mul({constant(ts.begin()->second), ts.begin()->first});
  std::vector<Id> as;
  std::vector<Q> ds;
  as.reserve(ts.size());
  ds.reserve(ts.size());
  for (auto &[n, c] : ts) {
    as.push_back(n);
    ds.push_back(std::move(c));
  }
  return add_node(std::move(as), std::move(ds));
}

// The sum node of nonzero terms in id order (at least two), as add() interns it.
inline auto Arena::add_node(std::vector<Id> as, std::vector<Q> ds) -> Id {
  // Facts and bounds read only stored nodes and these terms, in key order.
  return intern_lazy("add", as, ds, "", [&](size_t hashed) {
    Facts f{true, false, true};
    Bounds b = std::pair(Q(0), Q(0));
    for (size_t i = 0; i < as.size(); ++i) {
      const Q &c = ds[i];
      const auto &x = nodes[as[i]];
      f.finite &= x.facts.finite;
      f.nn &= c >= 0 && x.facts.nn;
      f.pos |= c > 0 && x.facts.pos;
      if (b && x.bounds) {
        Q l = x.bounds->first * c, h = x.bounds->second * c;
        b->first += std::min(l, h);
        b->second += std::max(l, h);
      } else
        b = {};
    }
    f.pos &= f.nn;
    return insert_node(hashed, "add", std::move(as), std::move(ds), "", f, std::move(b));
  });
}

inline auto Arena::mul(std::vector<Id> xs) -> Id {
  Q scalar(1);
  std::vector<Id> factors, es, natural_es, rest;
  for (Id i : xs) {
    const auto &n = nodes[i];
    if (n.op == "const")
      scalar *= n.data[0];
    else if (n.op == "mul") {
      scalar *= n.data[0];
      factors.insert(factors.end(), n.args.begin(), n.args.end());
    } else
      factors.push_back(i);
  }
  if (scalar == 0 && std::all_of(factors.begin(), factors.end(),
                                 [&](Id i) { return nodes[i].facts.finite; }))
    return zero;
  for (Id i : factors) {
    const auto &n = nodes[i];
    if (n.op == "exp2" && nodes[n.args[0]].facts.finite)
      es.push_back(n.args[0]);
    else if (n.op == "exp" && nodes[n.args[0]].facts.finite)
      natural_es.push_back(n.args[0]);
    else
      rest.push_back(i);
  }
  if (exact_ln2 != invalid) natural_log2_factors(rest);
  Id binary = es.empty() ? zero : add(es), natural = natural_es.empty() ? zero : add(natural_es);
  if (auto bases = exponent_bases(natural, binary)) std::tie(natural, binary) = *bases;
  if (binary != zero)
    rest.push_back(intern("exp2", {binary}, {}, "", {true, true, true}));
  if (natural != zero)
    rest.push_back(intern("exp", {natural}, {}, "", {true, true, true}));
  if (rest.empty())
    return constant(scalar);
  // Distribute only a single -infinity mask over a strictly positive scale.
  // The other branch must already be finite. Never form products of branch
  // combinations, and never treat zero * -infinity as zero.
  if (scalar > 0) {
    size_t masked = rest.size(); bool positive_others = true;
    for (size_t i=0;i<rest.size();++i) {
      const auto &n=nodes[rest[i]];
      bool candidate=n.op=="select" && n.args.size()==3 &&
        ((neginf(n.args[1]) && nodes[n.args[2]].facts.finite) ||
         (neginf(n.args[2]) && nodes[n.args[1]].facts.finite));
      if (candidate && masked==rest.size()) masked=i;
      else if (!n.facts.finite || !n.facts.pos) positive_others=false;
    }
    if (masked<rest.size() && positive_others &&
        (rest.size()>1 || scalar!=1)) {
      auto args=nodes[rest[masked]].args;
      bool negative_true=neginf(args[1]);
      std::vector<Id> positive{constant(scalar)};
      for(size_t i=0;i<rest.size();++i)if(i!=masked)positive.push_back(rest[i]);
      Id factor=mul(std::move(positive));
      Id value=mul({factor,args[negative_true?2:1]});
      ++stats["positive_mask_scale_normalizations"];
      return select(args[0],negative_true?args[1]:value,negative_true?value:args[2]);
    }
  }
  if (rest.size() == 1) {
    const auto &n = nodes[rest[0]];
    if (n.op == "infinity" && scalar != 0)
      return infinity(n.data[0].numerator().convert_to<int>() *
                      (scalar > 0 ? 1 : -1));
    if (scalar == 1)
      return rest[0];
    if (scalar == -1 && n.op == "clamp") {
      Id x=n.args[0];Q lo=-n.data[1],hi=-n.data[0];
      return clamp(neg(x),lo,hi);
    }
    if (n.op == "add")
      return add_scaled(n.args, n.data, scalar);  // add() of mul({constant(scalar * d_i), a_i}) (add_scaled)
  }
  std::sort(rest.begin(), rest.end());
  // Facts and bounds read only stored factor nodes and the scalar.
  return intern_lazy("mul", rest, std::span<const Q>(&scalar, 1), "", [&](size_t hashed) {
    Facts f{true, scalar > 0, scalar >= 0};
    bool extended_product=scalar>0; unsigned extended_factors=0;
    Bounds b = std::pair(scalar, scalar);
    for (Id i : rest) {
      const auto &n = nodes[i];
      f.finite &= n.facts.finite;
      f.pos &= n.facts.pos;
      f.nn &= n.facts.nn;
      if (!n.facts.finite) {
        ++extended_factors;
        extended_product &= n.facts.finite_or_negative_infinity();
      } else extended_product &= n.facts.pos;
      if (b && n.bounds) {
        std::array<Q, 4> vs{
            b->first * n.bounds->first, b->first * n.bounds->second,
            b->second * n.bounds->first, b->second * n.bounds->second};
        b = std::pair(*std::min_element(vs.begin(), vs.end()),
                      *std::max_element(vs.begin(), vs.end()));
      } else
        b = {};
    }
    f.finite_or_neginf=extended_product && extended_factors==1;
    if(f.finite && scalar>=0 && !f.nn) {
      bool nonnegative=true;
      for(size_t i=0;i<rest.size();) {
        size_t end=i+1;while(end<rest.size() && rest[end]==rest[i])++end;
        if((end-i)%2 && !nodes[rest[i]].facts.nn) {nonnegative=false;break;}
        i=end;
      }
      f.nn=nonnegative;
    }
    return insert_node(hashed, "mul", std::move(rest), {scalar}, "", f, std::move(b));
  });
}

inline auto Arena::floor_value(Id n, Bounds established) -> Id {
  if(auto v=value(n))return constant(Q(floorq(*v)));
  if(!nodes[n].facts.finite)throw Unsupported("floor requires finite input");
  Bounds bounds=established;
  if(nodes[n].bounds) {
    auto b=std::pair(Q(floorq(nodes[n].bounds->first)),Q(floorq(nodes[n].bounds->second)));
    if(bounds) b={std::max(b.first,bounds->first),std::min(b.second,bounds->second)};
    if(b.first>b.second)throw Unsupported("inconsistent floor bounds");
    bounds=b;
  }
  return intern("floor",{n},{},"",{true,bounds && bounds->first>0,bounds && bounds->first>=0},bounds);
}

inline auto Arena::exponential(Id n, bool base2) -> Id {
  if (n == zero)
    return one;
  if (neginf(n)) return zero;
  if (nodes[n].facts.finite)
    if (auto bases = base2 ? exponent_bases(zero, n) : exponent_bases(n, zero)) {
      ++stats["exact_exponential_base_changes"];
      return mul({exponential(bases->first, false), exponential(bases->second, true)});
    }
  // Only normalize a mask with an immediately eliminable -infinity arm.
  // Nested arbitrary Selects remain shared atoms; there is no path splitting.
  if (nodes[n].op=="select" && nodes[n].args.size()==3) {
    auto xs=nodes[n].args;
    bool nt=neginf(xs[1]), nf=neginf(xs[2]);
    if ((nt && nodes[xs[2]].facts.finite) ||
        (nf && nodes[xs[1]].facts.finite)) {
      Id e=exponential(xs[nt?2:1],base2);
      ++stats["masked_exponential_normalizations"];
      return select(xs[0],nt?zero:e,nt?e:zero);
    }
  }
  // Exp(x+c)=Exp(x)*Exp(c) remains defined for x in R union {-infinity}
  // and finite c. Match just this additive shell, not x's producer DAG.
  // The additive-shell rules below, for a raw sum given by its operands and coefficients (the
  // shell's own, or scaled by a positive constant for Exp(k * shell)).
  const auto raw_sum=[&](std::vector<Id> xs,std::vector<Q> coefficients)->std::optional<Id> {
    size_t extended=xs.size(); bool supported=true;
    for(size_t i=0;i<xs.size();++i)if(!nodes[xs[i]].facts.finite) {
      if(extended!=xs.size() || coefficients[i]<=0 ||
         !nodes[xs[i]].facts.finite_or_negative_infinity()) {supported=false;break;}
      extended=i;
    }
    // Do not chase an arbitrarily deep extended-real addition history.
    // Such a child remains an opaque, finitely summarized exponential.
    if(supported && extended<xs.size() && xs.size()>1 &&
       nodes[xs[extended]].op!="add_raw") {
      std::vector<Id> offsets;
      for(size_t i=0;i<xs.size();++i)if(i!=extended)
        offsets.push_back(mul({constant(coefficients[i]),xs[i]}));
      Id body=mul({constant(coefficients[extended]),xs[extended]});
      Id offset=add(std::move(offsets));
      Id masked=exponential(body,base2), scale=exponential(offset,base2);
      ++stats["masked_exponential_finite_offsets"];
      return mul({masked,scale});
    }
    // Several extended terms that are Selects on one condition p, each arm finite or -infinity,
    // with positive coefficients: the sum is select(p, sum of the true arms, sum of the false arms)
    // plus the finite terms, pointwise (no +infinity arises), so Exp of it is Exp of that one
    // Select, which the mask rule above normalizes. Inspects only this additive shell. Exact.
    Id condition=invalid;size_t selects=0;bool same=true;
    for(size_t i=0;i<xs.size() && same;++i) {
      if(nodes[xs[i]].facts.finite)continue;
      const auto &term=nodes[xs[i]];
      same=coefficients[i]>0 && term.op=="select" && term.args.size()==3 &&
           (condition==invalid || term.args[0]==condition) &&
           nodes[term.args[1]].facts.finite_or_negative_infinity() &&
           nodes[term.args[2]].facts.finite_or_negative_infinity();
      if(same){condition=term.args[0];++selects;}
    }
    if(same && selects>=2) {
      std::vector<Id> yes,no;
      for(size_t i=0;i<xs.size();++i) {
        const Id c=constant(coefficients[i]);
        if(nodes[xs[i]].facts.finite){yes.push_back(mul({c,xs[i]}));no.push_back(mul({c,xs[i]}));continue;}
        const auto arms=nodes[xs[i]].args;
        yes.push_back(mul({c,arms[1]}));no.push_back(mul({c,arms[2]}));
      }
      ++stats["masked_exponential_same_condition_sums"];
      return exponential(select(condition,add(std::move(yes)),add(std::move(no))),base2);
    }
    return std::nullopt;
  };
  if (nodes[n].op=="add_raw" && nodes[n].args.size()==nodes[n].data.size())
    if (auto result=raw_sum(nodes[n].args,nodes[n].data)) return *result;
  // Exp(k * W) for a constant k > 0 and W one of the two shells above. Pointwise on R union
  // {-infinity}: k * select(p, a, b) = select(p, k a, k b), and k * (sum_i c_i x_i) = sum_i (k c_i) x_i
  // (k * -infinity = -infinity for k > 0; the extended terms keep positive coefficients, so no
  // +infinity and no 0 * infinity arises). Side conditions: k is a positive constant; W is the
  // immediate operand; -infinity sits in one arm of a Select whose other arm is finite, or in the
  // extended terms of a raw sum that the rules above accept (one finite-or--infinity term with a
  // positive coefficient that is not itself a raw sum, or several Selects on one condition with
  // finite-or--infinity arms and positive coefficients); every other term is finite. Inspects only
  // this shell. Exact.
  if (nodes[n].op=="mul" && nodes[n].args.size()==1 && nodes[n].data.size()==1 && nodes[n].data[0]>0 &&
      !nodes[nodes[n].args[0]].facts.finite) {
    const Q k=nodes[n].data[0];
    const Id inner=nodes[n].args[0];
    const std::string shell=nodes[inner].op;
    const auto xs=nodes[inner].args;
    const auto coefficients=nodes[inner].data;
    if (shell=="select" && xs.size()==3) {
      const bool nt=neginf(xs[1]), nf=neginf(xs[2]);
      if ((nt && nodes[xs[2]].facts.finite) || (nf && nodes[xs[1]].facts.finite)) {
        const Id e=exponential(mul({constant(k),xs[nt?2:1]}),base2);
        ++stats["masked_exponential_scaled_selects"];
        return select(xs[0],nt?zero:e,nt?e:zero);
      }
    } else if (shell=="add_raw" && xs.size()==coefficients.size()) {
      std::vector<Q> scaled;
      for (const Q &c:coefficients) scaled.push_back(c*k);
      if (auto result=raw_sum(xs,std::move(scaled))) {
        ++stats["masked_exponential_scaled_sums"];
        return *result;
      }
    }
  }
  // Exp(k * max(select(p, -inf, a_1), ..., select(p, -inf, a_n))), k > 0, each a_i finite, one
  // condition p and -infinity on the same arm (or the mirror). Pointwise the max is
  // select(p, -infinity, max(a_1, ..., a_n)) (a max with a finite operand is already finite and
  // never reaches this point), and k * (-infinity) = -infinity, so Exp of it is Exp of that one
  // Select, which the mask rule above normalizes. Inspects only this shell. Exact.
  {
    Q scale(1);Id inner=n;
    if(nodes[n].op=="mul" && nodes[n].args.size()==1 && nodes[n].data.size()==1 && nodes[n].data[0]>0) {
      scale=nodes[n].data[0];inner=nodes[n].args[0];
    }
    if(!nodes[inner].facts.finite && nodes[inner].op=="max" && nodes[inner].args.size()>=2) {
      const auto &operands=nodes[inner].args;
      Id condition=invalid;int infinite_arm=0;std::vector<Id> arms;
      for(Id x:operands) {
        const auto &term=nodes[x];
        const int arm=term.op=="select" && term.args.size()==3 ?
            (neginf(term.args[1]) && nodes[term.args[2]].facts.finite ? 1 :
             neginf(term.args[2]) && nodes[term.args[1]].facts.finite ? 2 : 0) : 0;
        if(arm==0 || (condition!=invalid && (term.args[0]!=condition || arm!=infinite_arm))) {arms.clear();break;}
        condition=term.args[0];infinite_arm=arm;arms.push_back(term.args[arm==1?2:1]);
      }
      if(arms.size()==operands.size()) {
        const Id finite=mul({constant(scale),maximum(std::move(arms))}), ninf=infinity(-1);
        ++stats["masked_exponential_same_condition_maxima"];
        return exponential(infinite_arm==1 ? select(condition,ninf,finite) : select(condition,finite,ninf),base2);
      }
    }
  }
  // Keep the identity and square forms consistent with Power. Inspect only
  // the immediate exponent: do not distribute or search its producer DAG.
  const auto &exponent = nodes[n];
  const char *logop = base2 ? "log2" : "log";
  if (exponent.op == logop && exponent.facts.finite)
    return exponent.args[0];
  if (exponent.op == "mul" && exponent.data[0] == 2 &&
      exponent.args.size() == 1) {
    const auto &log = nodes[exponent.args[0]];
    if (log.op == logop && log.facts.finite) {
      Id base = log.args[0];
      return mul({base, base});
    }
  }
  bool f = nodes[n].facts.finite;
  bool extended=nodes[n].facts.finite_or_negative_infinity();
  return intern(base2 ? "exp2" : "exp", {n}, {}, "", {extended, f, extended});
}

} // namespace rg
