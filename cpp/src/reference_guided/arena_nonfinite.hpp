#pragma once
#include "core.hpp"

namespace rg {

// Whether the Boolean c implies the Boolean q, by two local checks: q is c or one of c's factors
// (c a product of Booleans holds only when every factor does); or q compares an integer x with a
// constant, c has a factor [x != e] with e an end of x's bounds [lo, hi] (or a factor [x == e]), and
// q holds on every integer of the remaining interval (at e). Sufficient, not complete. O(factors).
inline auto Arena::boolean_implies(Id c,Id q) -> bool {
  if(c==q) return true;
  std::vector<Id> factors;
  {
    const auto &n=nodes[c];
    if(n.op=="mul" && n.data.size()==1 && n.data[0]==1) factors=n.args; else factors={c};
  }
  for(Id f:factors) if(f==q) return true;
  for(Id f:factors) if(!boolean_node(f)) return false;
  const auto goal=nodes[q];
  if(goal.op!="compare" || goal.args.size()!=2 || !goal.data.empty()) return false;
  const auto k=value(goal.args[1]);
  const Id x=goal.args[0];
  const auto b=nodes[x].bounds;
  if(!k || !b || !nodes[x].facts.finite || !known_bits(x).integer ||
     b->first.denominator()!=1 || b->second.denominator()!=1) return false;
  for(Id f:factors) {
    const auto &fn=nodes[f];
    if(fn.op!="compare" || (fn.tag!="ne" && fn.tag!="eq") || fn.args.size()!=2 || !fn.data.empty() || fn.args[0]!=x) continue;
    const auto excluded=value(fn.args[1]);
    if(!excluded || excluded->denominator()!=1) continue;
    Q lo=b->first, hi=b->second;
    if(fn.tag=="eq") lo=hi=*excluded; // the factor fixes x
    else if(*excluded==lo) lo+=1; else if(*excluded==hi) hi-=1; else continue;
    if(lo>hi) return true; // the factor never holds
    const std::string &t=goal.tag;
    if((t=="ge" && lo>=*k) || (t=="gt" && lo>*k) || (t=="le" && hi<=*k) || (t=="lt" && hi<*k) ||
       (t=="ne" && (*k<lo || *k>hi)) || (t=="eq" && lo==hi && lo==*k)) return true;
  }
  return false;
}

// select([x == lo], lo + 1, x) as max(lo + 1, x) (Arena::select, rule clamped sentinel): x a finite
// integer whose lower bound is the integer lo, either operand order of the comparison. O(1).
inline auto Arena::sentinel_clamp(Id p, Id yes, Id no) -> std::optional<Id> {
  const auto &c = nodes[p];
  if (c.op != "compare" || c.tag != "eq" || c.args.size() != 2 || !c.data.empty()) return {};
  for (unsigned side = 0; side != 2; ++side) {
    const Id x = c.args[side];
    const auto k = value(c.args[1 - side]);
    const auto &b = nodes[x].bounds;
    if (x != no || !k || k->denominator() != 1 || !nodes[x].facts.finite || !b || b->first != *k ||
        value(yes) != *k + 1 || !known_bits(x).integer) continue;
    ++stats["sentinel_clamp_selects"];
    return maximum({yes, x});
  }
  return {};
}

// The Max m of a condition c = [m == -inf] (either operand order) when m is not finite, else invalid.
inline auto Arena::neginf_max_comparison(Id c) const -> Id {
  const auto &n = nodes[c];
  if (n.op != "compare" || n.tag != "eq" || n.args.size() != 2 || !n.data.empty()) return invalid;
  for (unsigned side = 0; side != 2; ++side) {
    const Id m = n.args[side];
    if (!neginf(n.args[1 - side]) || nodes[m].facts.finite || !nodes[m].facts.finite_or_negative_infinity())
      continue;
    Id inner = m;
    if (nodes[m].op == "mul" && nodes[m].args.size() == 1 && nodes[m].data.size() == 1 && nodes[m].data[0] > 0)
      inner = nodes[m].args[0];
    if (nodes[inner].op == "max") return m;
  }
  return invalid;
}

// Whether c = [m == -inf] forces x = 0: x is a finite Select select(q, 0, y) for a condition q that
// m = -inf forces (neginf_max_conditions), a finite product with such a factor (the other factors are
// finite), or a finite Sum, or product with a Sum factor, whose terms are all forced 0 this way, through
// any nesting of such Sums (an online-softmax row sum rescaled once per KV block nests one Sum per block).
// Memoized per node within the query; at most neginf_zero_visit_limit visited nodes, beyond which the
// answer is false. Sufficient, not complete. O(visited terms * factors + conditions).
inline auto Arena::neginf_forces_zero(Id c, Id x) -> bool {
  const Id m = neginf_max_comparison(c);
  if (m == invalid || !nodes[x].facts.finite) return false;
  const auto &forced = neginf_max_conditions(m);
  if (forced.empty()) return false;
  const auto zero_factor = [&](Id f) {
    const auto &s = nodes[f];
    return s.op == "select" && s.args.size() == 3 && s.args[1] == zero &&
           std::find(forced.begin(), forced.end(), s.args[0]) != forced.end();
  };
  constexpr size_t neginf_zero_visit_limit = size_t(1) << 16;
  std::unordered_map<Id, bool> known;
  size_t visits = 0; bool cut = false;
  // A finite term is 0 when it is such a Select, a product with such a factor, or a Sum (or a
  // product with a Sum factor) whose every term is 0 in this sense.
  std::function<bool(Id)> zero_term = [&](Id t) -> bool {
    if (cut) return false;
    if (auto it = known.find(t); it != known.end()) return it->second;
    if (++visits > neginf_zero_visit_limit) { cut = true; return false; }
    const auto &n = nodes[t];
    bool result = false;
    if (!n.facts.finite) result = false;
    else if (zero_factor(t)) result = true;
    else if (n.op == "add" && n.args.size() == n.data.size()) {
      const auto terms = n.args;
      result = terms.size() <= 4096 && std::all_of(terms.begin(), terms.end(), [&](Id u) { return zero_term(u); });
    } else if (n.op == "mul" && n.data.size() == 1 && n.args.size() <= 16) {
      const auto factors = n.args;
      result = std::any_of(factors.begin(), factors.end(), [&](Id f) {
        return zero_factor(f) || (nodes[f].op == "add" && zero_term(f));
      });
    }
    known.emplace(t, result);
    return result;
  };
  const bool forced_zero = zero_term(x);
  return forced_zero && !cut;
}

// [s == -inf] for an extended sum s = sum_i c_i t_i (a raw sum): when every non-finite term has a
// positive coefficient and is either select(C, -inf, F) with F finite (it is -inf exactly when
// C != 0) or a product of finite positive factors and one log(X) or log2(X) of a finite
// nonnegative X (it is -inf exactly when X = 0), then s = -inf exactly when one of those
// conditions holds (the finite terms add a finite amount; no +inf and no undefined term occurs).
// When one condition is [X == 0] and every other condition c is [m == -inf] forcing X = 0
// (neginf_forces_zero), that disjunction is [X == 0] itself. Returns it, or nullopt. Exact.
// O(terms + forced-zero checks).
inline auto Arena::neginf_sum_condition(Id s) -> std::optional<Id> {
  const auto &n = nodes[s];
  if (n.args.size() != n.data.size() || n.args.size() < 2 || n.args.size() > 64) return {};
  const auto args = n.args;
  const auto data = n.data;
  std::vector<Id> masks;
  Id mass = invalid;
  for (size_t i = 0; i < args.size(); ++i) {
    const auto &t = nodes[args[i]];
    if (t.facts.finite) continue;
    if (data[i] <= 0) return {};
    if (t.op == "select" && t.args.size() == 3 && neginf(t.args[1]) && nodes[t.args[2]].facts.finite) {
      masks.push_back(t.args[0]);
      continue;
    }
    const std::vector<Id> factors = t.op == "mul" && t.data.size() == 1 && t.data[0] > 0 ? t.args : std::vector<Id>{args[i]};
    if (t.op == "mul" && (t.data.size() != 1 || t.data[0] <= 0)) return {};
    Id logarithm = invalid;
    for (Id f : factors) {
      const auto &g = nodes[f];
      if (g.facts.finite && g.facts.pos) continue;
      if ((g.op == "log" || g.op == "log2") && g.args.size() == 1 && logarithm == invalid) { logarithm = f; continue; }
      return {};
    }
    if (logarithm == invalid || mass != invalid) return {};
    const Id x = nodes[logarithm].args[0];
    if (!nodes[x].facts.finite || !nodes[x].facts.nn) return {};
    mass = x;
  }
  if (mass == invalid) return {};
  for (Id c : masks)
    if (neginf_max_comparison(c) == invalid || !neginf_forces_zero(c, mass)) return {};
  return compare("eq", mass, zero);
}

// The arm B of select([X == 0], A, B) (Arena::select, rule guard of a zero test) with every Select
// select(c, u, w) on a condition c = [m == -inf] that forces X = 0 (neginf_forces_zero) replaced by w:
// B is taken only where X != 0, where c is false. Only non-finite shells are searched (such a Select
// with an -inf arm is not finite; finite subterms are kept), through add, add_raw, mul, recip, exp,
// exp2 and Select arms, at most 64 nodes; each rebuilt shell is built by its constructor. Returns
// B itself when nothing is replaced. Exact.
inline auto Arena::neginf_guarded_arm(Id p, Id arm) -> std::optional<Id> {
  const auto &c = nodes[p];
  if (c.op != "compare" || c.tag != "eq" || c.args.size() != 2 || !c.data.empty()) return {};
  Id x = invalid;
  if (c.args[1] == zero) x = c.args[0]; else if (c.args[0] == zero) x = c.args[1];
  if (x == invalid || !nodes[x].facts.finite || nodes[arm].facts.finite) return {};
  std::unordered_map<Id, Id> memo;
  std::unordered_map<Id, bool> forcing;
  size_t visits = 0;
  bool failed = false, replaced = false;
  const std::function<Id(Id)> rebuild = [&](Id id) -> Id {
    if (failed) return id;
    if (nodes[id].facts.finite || nodes[id].args.empty()) return id;
    if (auto it = memo.find(id); it != memo.end()) return it->second;
    if (++visits > 64) { failed = true; return id; }
    const std::string op = nodes[id].op;
    const auto args = nodes[id].args;
    const auto data = nodes[id].data;
    Id result = id;
    if (op == "select" && args.size() == 3) {
      bool forces = false;
      if (neginf_max_comparison(args[0]) != invalid) {
        auto [it, fresh] = forcing.emplace(args[0], false);
        if (fresh) it->second = neginf_forces_zero(args[0], x);
        forces = it->second;
      }
      if (forces) { replaced = true; result = rebuild(args[2]); }
      else {
        const Id yes = rebuild(args[1]), no = rebuild(args[2]);
        if (yes != args[1] || no != args[2]) result = select(args[0], yes, no);
      }
    } else if (op == "add" || op == "add_raw" || op == "mul" || op == "recip" || op == "exp" || op == "exp2") {
      std::vector<Id> rebuilt; bool changed = false;
      for (Id y : args) { rebuilt.push_back(rebuild(y)); changed |= rebuilt.back() != y; }
      if (changed) {
        if (op == "add" || op == "add_raw") {
          if (data.size() != rebuilt.size()) { failed = true; return id; }
          std::vector<Id> terms;
          for (size_t j = 0; j < rebuilt.size(); ++j) terms.push_back(mul({constant(data[j]), rebuilt[j]}));
          result = add(std::move(terms));
        } else if (op == "mul") {
          if (data.size() != 1) { failed = true; return id; }
          rebuilt.push_back(constant(data[0]));
          result = mul(std::move(rebuilt));
        } else if (op == "recip") result = recip(rebuilt[0]);
        else result = exponential(rebuilt[0], op == "exp2");
      }
    }
    memo.emplace(id, result);
    return result;
  };
  const Id result = rebuild(arm);
  if (failed || !replaced) return {};
  return result;
}

// Whether s is 0 wherever g is 0 (s zero-preserving in g): s is g; a product of finite factors one of
// which is zero-preserving in g (0 times finite factors is 0); clamp(t, lo, hi) with lo <= 0 <= hi of such
// a t; or a max of such a t and constants <= 0 (the max of 0 and nonpositive constants is 0). Sufficient,
// not complete. At most 16 levels. O(nodes visited).
inline auto Arena::zero_preserving(Id s, Id g, unsigned depth) const -> bool {
  if (s == g) return true;
  if (depth >= 16) return false;
  const auto &n = nodes[s];
  if (n.op == "mul" && n.data.size() == 1 && n.data[0] != 0 && !n.args.empty()) {
    bool found = false;
    for (Id f : n.args) {
      if (!found && zero_preserving(f, g, depth + 1)) { found = true; continue; }
      if (!nodes[f].facts.finite) return false;
    }
    return found;
  }
  if (n.op == "clamp" && n.args.size() == 1 && n.data.size() == 2)
    return n.data[0] <= 0 && n.data[1] >= 0 && zero_preserving(n.args[0], g, depth + 1);
  if (n.op == "max" && !n.args.empty()) {
    bool found = false;
    for (Id y : n.args) {
      if (!found && zero_preserving(y, g, depth + 1)) { found = true; continue; }
      const auto v = value(y);
      if (!v || *v > 0) return false;
    }
    return found;
  }
  return false;
}

// Rule (zero-guarded reciprocal of a quotient): in select([s == 0], A, B) (either operand order) the arm
// B is taken only where s != 0. A reciprocal recip(q) with q = s * recip(g) (the product q without its
// one factor recip(g) is s itself, g finite) equals g * recip(s) there: s is 0 wherever g is
// (zero_preserving), so s != 0 gives g != 0, q = s / g is finite and nonzero, and 1 / (s / g) = g / s,
// e.g. an NVFP4 output scale 1 / (sf * (1 / global_scale)) on its sf != 0 arm. B is that reciprocal or a
// product of finite factors and it; the rebuilt arm is returned (Arena::guarded_reciprocal then proves it
// finite on the arm), or nullopt. Exact. O(factors + zero_preserving).
inline auto Arena::zero_guarded_quotient_arm(Id p, Id arm) -> std::optional<Id> {
  const auto &c = nodes[p];
  if (c.op != "compare" || c.tag != "eq" || c.args.size() != 2 || !c.data.empty()) return {};
  Id s = invalid;
  if (c.args[1] == zero) s = c.args[0]; else if (c.args[0] == zero) s = c.args[1];
  if (s == invalid || !nodes[s].facts.finite) return {};
  const auto quotient = [&](Id r) -> std::optional<Id> {
    if (nodes[r].op != "recip" || nodes[r].args.size() != 1) return {};
    const Id q = nodes[r].args[0];
    if (nodes[q].op != "mul" || nodes[q].data.size() != 1 || nodes[q].args.size() < 2) return {};
    const auto args = nodes[q].args; // copied: interning below may move nodes
    const Q coefficient = nodes[q].data[0];
    Id g = invalid;
    std::vector<Id> rest{constant(coefficient)};
    for (Id f : args) {
      if (g == invalid && nodes[f].op == "recip" && nodes[f].args.size() == 1 && nodes[nodes[f].args[0]].facts.finite) {
        g = nodes[f].args[0];
        continue;
      }
      rest.push_back(f);
    }
    if (g == invalid || mul(std::move(rest)) != s || !zero_preserving(s, g)) return {};
    return mul({g, recip(s)});
  };
  if (auto direct = quotient(arm)) return direct;
  if (nodes[arm].op != "mul" || nodes[arm].data.size() != 1 || nodes[arm].args.size() > 16) return {};
  const auto factors = nodes[arm].args;
  const Q coefficient = nodes[arm].data[0];
  std::vector<Id> rebuilt{constant(coefficient)};
  bool replaced = false;
  for (Id f : factors) {
    if (!replaced)
      if (auto q = quotient(f)) { rebuilt.push_back(*q); replaced = true; continue; }
    if (!nodes[f].facts.finite) return {};
    rebuilt.push_back(f);
  }
  if (!replaced) return {};
  return mul(std::move(rebuilt));
}

// Rule (same-condition selection inside an arm): in select(p, A, B) the arm A is the
// value only where p holds (truth = true) and B only where p does not hold (truth = false). On that region a
// Select select(p, X, Y) on the same condition node p is X (resp. Y), whatever X and Y are elsewhere, so
// replacing it by that arm inside A (resp. B) changes neither arm's value on its region. The replacement is
// made below pure operations whose value depends only on their operands' values: reciprocals, sums (add),
// products (mul), absolute values, maxima, comparisons, exponentials and other Selects (whose conditions are
// visited too); the operations are rebuilt by their Arena constructors. Other nodes are kept as they are (a
// Fold's body is not entered: its binder is not p's context). E.g. y = x * select(c, 0, recip(select(c, 0, 2^k)))
// has the else arm recip(2^k): finite, so a NaN test y != y of it is decided. Exact. Returns the rebuilt arm
// when some Select was replaced, else nullopt. At most same_condition_visit_limit nodes and
// same_condition_depth_limit levels (a deeper or further node is kept: still exact, only incomplete). O(64).
inline auto Arena::same_condition_arm(Id p, Id arm, bool truth) -> std::optional<Id> {
  return rewrite_arm(arm, [&](Id x) -> std::optional<Id> {
    const Node &n = nodes[x];
    if (n.op == "select" && n.args.size() == 3 && n.args[0] == p) return n.args[truth ? 1 : 2];
    return {};
  }, false);
}

// The shared arm rewriter of the rules that know a value only on one arm's region (same_condition_arm,
// region_decided_arms, boundary_point_select): a node for which `replace` gives a
// value is replaced by it (and that value is visited in turn; the node itself means: kept, not entered); otherwise the node is rebuilt from its visited
// operands by its Arena constructor when it is a pure operation of their values: reciprocal, sum (add),
// product (mul), absolute value, maximum, comparison, exponential, Select, and with integer_ops also the
// integer quotient and remainder by a constant and the floating encoding (floatbits). An encoding is rebuilt
// only when its operand became the constant 0 and its bounds exclude the sign bit (every encoding of the value
// has a clear sign bit): the encoding of that zero is +0, 0. Any other node is kept (a Fold's body is not
// entered). Exact whenever each replacement equals the replaced node on the arm's region: the rebuilt arm then
// equals the arm there, also when a node is kept (an incomplete rewrite). Returns the rebuilt arm when it
// changed, else nullopt. At most same_condition_visit_limit rebuilt nodes and same_condition_depth_limit
// levels. O(64).
inline auto Arena::rewrite_arm(Id arm, const std::function<std::optional<Id>(Id)> &replace, bool integer_ops)
    -> std::optional<Id> {
  std::unordered_map<Id, Id> memo;
  size_t visits = 0;
  std::function<Id(Id, unsigned)> visit = [&](Id x, unsigned depth) -> Id {
    if (auto it = memo.find(x); it != memo.end()) return it->second;
    const Node &n = nodes[x];
    Id out = x;
    const auto integer_op = [&] {
      return integer_ops && n.args.size() == 1 && n.data.size() == 1 &&
             (((n.op == "idiv" || n.op == "imod") && n.data[0].denominator() == 1 && n.data[0] > 0) ||
              (n.op == "floatbits" && n.data[0].denominator() == 1 && n.data[0] >= 16 && n.data[0] <= 64));
    };
    if (const auto replaced = replace(x)) {
      // A replacement by the node itself keeps it without entering it.
      out = *replaced == x ? x : depth < same_condition_depth_limit ? visit(*replaced, depth + 1) : *replaced;
    } else if (depth < same_condition_depth_limit && visits < same_condition_visit_limit && !n.args.empty() &&
               (n.op == "recip" || n.op == "mul" || (n.op == "add" && n.args.size() == n.data.size()) ||
                n.op == "abs" || n.op == "max" || (n.op == "compare" && n.args.size() == 2) ||
                ((n.op == "exp2" || n.op == "exp") && n.args.size() == 1) || (n.op == "select" && n.args.size() == 3) ||
                integer_op())) {
      ++visits;
      const std::string op = n.op, tag = n.tag;
      const std::vector<Id> args = n.args;
      const std::vector<Q> data = n.data;
      const Bounds bounds = n.bounds;
      std::vector<Id> xs;
      bool changed = false;
      for (Id y : args) { xs.push_back(visit(y, depth + 1)); changed = changed || xs.back() != y; }
      if (changed) {
        if (op == "recip") out = recip(xs[0]);
        else if (op == "mul") { if (!data.empty()) xs.push_back(constant(data[0])); out = mul(std::move(xs)); }
        else if (op == "add") {
          for (size_t j = 0; j < xs.size(); ++j) xs[j] = mul({constant(data[j]), xs[j]});
          out = add(std::move(xs));
        } else if (op == "abs") out = absolute(xs[0]);
        else if (op == "max") out = maximum(std::move(xs));
        else if (op == "compare") out = compare(tag, xs[0], xs[1]);
        else if (op == "exp2" || op == "exp") out = exponential(xs[0], op == "exp2");
        else if (op == "idiv") out = idiv(xs[0], data[0].numerator());
        else if (op == "imod") out = imod(xs[0], data[0].numerator());
        else if (op == "floatbits") {
          const auto v = value(xs[0]);
          const unsigned w = data[0].numerator().convert_to<unsigned>();
          if (v && *v == 0 && bounds && bounds->second < Q(pow2(w - 1))) out = zero;
        } else out = select(xs[0], xs[1], xs[2]);
      }
    }
    memo.emplace(x, out);
    return out;
  };
  const Id result = visit(arm, 0);
  if (result == arm) return {};
  return result;
}

// Rule (nested Boolean selection with constant arms): select(p, select(q, x, y), y) = select(p * q, x, y) and
// select(p, select(q, y, x), y) = select(p * not q, x, y), for Booleans p and q (boolean_node), constants x and
// y, and not q the complementary comparison of a comparison q of finite operands (eq/ne, lt/ge, le/gt). Each
// side is x exactly where p and q (resp. p and not q) hold, else y; e.g. a sign bit set only on a nonzero
// code, where((s < 0) & (idx != 0), 8, 0), compiled as nested selp. Returns the product form, or nullopt.
// Exact. O(1).
inline auto Arena::nested_boolean_select(Id p, Id a, Id b) -> std::optional<Id> {
  if (!value(b) || nodes[a].op != "select" || nodes[a].args.size() != 3) return {};
  const Id q = nodes[a].args[0], yes = nodes[a].args[1], no = nodes[a].args[2];
  if (!value(yes) || !value(no) || (yes != b && no != b) || yes == no) return {};
  if (!boolean_node(p) || !boolean_node(q)) return {};
  // Constant arms: the bounds of the result are inferred (both arms are bounded).
  if (no == b) return select(mul({p, q}), yes, b, true);
  const auto &c = nodes[q];
  if (c.op != "compare" || c.args.size() != 2 || !c.data.empty() || !nodes[c.args[0]].facts.finite ||
      !nodes[c.args[1]].facts.finite) return {};
  static const std::map<std::string, std::string> opposite{{"eq", "ne"}, {"ne", "eq"}, {"lt", "ge"},
                                                           {"ge", "lt"}, {"le", "gt"}, {"gt", "le"}};
  const auto found = opposite.find(c.tag);
  if (found == opposite.end()) return {};
  const Id left = c.args[0], right = c.args[1];
  const Id negated = compare(found->second, left, right);
  return select(mul({p, negated}), no, b, true);
}

} // namespace rg
