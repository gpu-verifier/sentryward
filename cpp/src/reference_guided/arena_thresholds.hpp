#pragma once
// Rules for threshold chains, comparisons decided on an arm's region, the boundary point of a
// one-sided guard, the canonical indicator of a sum term, and the least nonzero magnitude of values built from
// typed floating reads. Each rule is exact over the ideal reals (no NaN; every compared value proved finite).
namespace rg {

// A comparison q of a non-constant value x with a constant c, either way round: (x, c). nullopt otherwise. O(1).
inline auto Arena::compared_with_constant(Id q) const -> std::optional<std::pair<Id, Q>> {
  const auto &n = nodes[q];
  if (n.op != "compare" || n.args.size() != 2 || !n.data.empty()) return {};
  const auto left = value(n.args[0]), right = value(n.args[1]);
  if (right && !left) return std::pair(n.args[0], *right);
  if (left && !right) return std::pair(n.args[1], *left);
  return {};
}

// The real interval of x where the comparison q of x with a constant c holds (holds) or fails (!holds):
// (-inf, c), (-inf, c], [c, c], [c, +inf) or (c, +inf); nullopt for x != c (not an interval) and other q.
// Exact for a finite x (the complement of a comparison of finite reals is the complementary comparison). O(1).
inline auto Arena::comparison_region(Id q, bool holds) const -> std::optional<RealRegion> {
  const auto cx = compared_with_constant(q);
  if (!cx) return {};
  const auto &n = nodes[q];
  std::string op = n.args[0] == cx->first ? n.tag : reverse_comparison(n.tag);
  if (!holds) op = complement_comparison(op);
  const Q &c = cx->second;
  RealRegion r;
  if (op == "lt") { r.hi = c; r.hi_open = true; }
  else if (op == "le") r.hi = c;
  else if (op == "gt") { r.lo = c; r.lo_open = true; }
  else if (op == "ge") r.lo = c;
  else if (op == "eq") { r.lo = c; r.hi = c; }
  else return {};
  return r;
}

namespace region_detail {
inline auto intersect(Arena::RealRegion r, const Arena::RealRegion &s) -> Arena::RealRegion {
  if (s.lo && (!r.lo || *s.lo > *r.lo || (*s.lo == *r.lo && s.lo_open))) { r.lo = s.lo; r.lo_open = s.lo_open; }
  if (s.hi && (!r.hi || *s.hi < *r.hi || (*s.hi == *r.hi && s.hi_open))) { r.hi = s.hi; r.hi_open = s.hi_open; }
  return r;
}
inline bool empty(const Arena::RealRegion &r) {
  return r.lo && r.hi && (*r.lo > *r.hi || (*r.lo == *r.hi && (r.lo_open || r.hi_open)));
}
// r is a subset of t.
inline bool within(const Arena::RealRegion &r, const Arena::RealRegion &t) {
  if (empty(r)) return true;
  if (t.lo && (!r.lo || *r.lo < *t.lo || (*r.lo == *t.lo && t.lo_open && !r.lo_open))) return false;
  if (t.hi && (!r.hi || *r.hi > *t.hi || (*r.hi == *t.hi && t.hi_open && !r.hi_open))) return false;
  return true;
}
} // namespace region_detail

// Whether the comparison q of x with a constant holds everywhere (true) or nowhere (false) on the real
// region r of x; nullopt when it is not decided there or q is not such a comparison. x != c is decided as the
// negation of x == c. Exact for a finite x. O(1).
inline auto Arena::decide_on_region(Id q, Id x, const RealRegion &r) const -> std::optional<bool> {
  const auto cx = compared_with_constant(q);
  if (!cx || cx->first != x) return {};
  const auto &n = nodes[q];
  const std::string op = n.args[0] == x ? n.tag : reverse_comparison(n.tag);
  if (op == "ne") {
    RealRegion point;
    point.lo = cx->second; point.hi = cx->second;
    if (region_detail::within(r, point)) return false;
    if (region_detail::empty(region_detail::intersect(r, point))) return true;
    return {};
  }
  const auto truth = comparison_region(q, true);
  if (!truth) return {};
  if (region_detail::within(r, *truth)) return true;
  if (region_detail::empty(region_detail::intersect(r, *truth))) return false;
  return {};
}

// The region of x where the comparison p holds (holds) or fails, narrowed by x's proved bounds.
namespace region_detail {
inline auto narrowed(const Arena &a, Id p, Id x, bool holds) -> std::optional<Arena::RealRegion> {
  auto r = a.comparison_region(p, holds);
  if (!r) return {};
  if (const auto &b = a.nodes[x].bounds; b && a.nodes[x].facts.finite) {
    Arena::RealRegion own;
    own.lo = b->first; own.hi = b->second;
    r = intersect(*r, own);
  }
  return r;
}
} // namespace region_detail

// Threshold chains (the rule itself is ExponentialPolynomial::threshold_chain_polynomial,
// a normal-form rule: the Arena keeps the chain's spelling, so bit and word analyses of codes read it as written).
// chain_region: for p = (x op c) in the eq/le/lt polarity with a finite non-constant x and a constant c, x and
// the region of x where p holds (holds) or fails, narrowed by x's bounds. O(1).
inline auto Arena::chain_region(Id p, bool holds) const -> std::optional<std::pair<Id, RealRegion>> {
  const auto &pn = nodes[p];
  if (pn.op != "compare" || (pn.tag != "eq" && pn.tag != "le" && pn.tag != "lt")) return {};
  const auto cp = compared_with_constant(p);
  if (!cp || !nodes[cp->first].facts.finite) return {};
  const auto region = region_detail::narrowed(*this, p, cp->first, holds);
  if (!region) return {};
  return std::pair(cp->first, *region);
}

// decided_indicator: an atom t that is a 0/1-valued function of one comparison of x with a constant, decided on
// the region r: a Select select(q, z0, z1) with constant arms and q in the eq/le/lt polarity (canonical when
// z0 = 0, z1 = 1), or a comparison used as a number (finite operands): q itself (z0 = 1, z1 = 0) for eq/le/lt,
// select(complement, 0, 1)'s condition for ne/ge/gt. Returns q, z0, z1 and q's truth there; nullopt otherwise.
// O(1) (one comparison constructor for a ne/ge/gt atom).
inline auto Arena::decided_indicator(Id t, Id x, const RealRegion &r) -> std::optional<DecidedIndicator> {
  const auto &tn = nodes[t];
  DecidedIndicator out{};
  if (tn.op == "select" && tn.args.size() == 3) {
    const auto z0 = value(tn.args[1]), z1 = value(tn.args[2]);
    const auto &qn = nodes[tn.args[0]];
    if (!z0 || !z1 || qn.op != "compare" || (qn.tag != "eq" && qn.tag != "le" && qn.tag != "lt")) return {};
    out = {tn.args[0], *z0, *z1, false, *z0 == 0 && *z1 == 1};
  } else if (tn.op == "compare" && tn.args.size() == 2 && tn.data.empty() && nodes[tn.args[0]].facts.finite &&
             nodes[tn.args[1]].facts.finite) {
    if (tn.tag == "eq" || tn.tag == "le" || tn.tag == "lt") out = {t, Q(1), Q(0), false, false};
    else {
      const Id l = tn.args[0], rr = tn.args[1];
      const Id q = compare(tn.tag == "ne" ? "eq" : tn.tag == "ge" ? "lt" : "le", l, rr);
      if (nodes[q].op != "compare") return {};
      out = {q, Q(0), Q(1), false, false};
    }
  } else return {};
  const auto truth = decide_on_region(out.q, x, r);
  if (!truth) return {};
  out.holds = *truth;
  return out;
}

// The canonical indicator select(q, 0, 1) of a comparison q (eq/le/lt polarity), memoized per q so that normal
// forms and sums that ask for it repeatedly do not rerun the Select constructor's rules. O(1) after the first.
inline auto Arena::indicator_select(Id q) -> Id {
  if (const auto it = indicator_select_cache.find(q); it != indicator_select_cache.end()) return it->second;
  const Id s = select(q, zero, one, true);
  indicator_select_cache.emplace(q, s);
  return s;
}

// Rule (comparisons decided on an arm's region): in select(p, A, B) with p = (x <= c) or
// (x < c) (either way round) for a finite x and a constant c, A is the value only where p holds and B only where
// it fails, so a comparison of the same x with a constant inside A (resp. B) whose outcome is the same on all
// of that region (narrowed by x's bounds) is that constant there; e.g. inside the else arm of select(v <= 0,
// 0, B) with v >= 0, v == 0 is 0. Replaced through the shared arm rewriter (rewrite_arm, with integer
// quotients, remainders and encodings). Exact (pointwise on each arm's region). Gate: x has at least two
// comparisons with constants (constant_comparisons), else no other one can occur in an arm. O(64) per arm.
inline auto Arena::region_decided_arms(Id p, Id a, Id b) -> std::optional<std::pair<Id, Id>> {
  const auto &pn = nodes[p];
  if (pn.op != "compare" || (pn.tag != "le" && pn.tag != "lt")) return {};
  const auto cp = compared_with_constant(p);
  if (!cp) return {};
  const Id x = cp->first;
  if (!nodes[x].facts.finite) return {};
  if (const auto it = constant_comparisons.find(x); it == constant_comparisons.end() || it->second < 2) return {};
  std::optional<Id> arms[2];
  for (const bool holds : {true, false}) {
    const Id arm = holds ? a : b;
    if (value(arm)) continue;
    const auto region = region_detail::narrowed(*this, p, x, holds);
    if (!region) continue;
    arms[holds ? 0 : 1] = rewrite_arm(arm, [&](Id n) -> std::optional<Id> {
      // x itself and an undecided comparison of x are kept without entering them (no comparison of x lies
      // inside x, and an undecided comparison's operands are x and a constant).
      if (n == x) return n;
      if (nodes[n].op != "compare") return {};
      if (const auto d = decide_on_region(n, x, *region)) return constant(Q(int(*d)));
      if (const auto cx = compared_with_constant(n); cx && cx->first == x) return n;
      return {};
    }, true);
  }
  if (!arms[0] && !arms[1]) return {};
  ++stats["region_decided_arm_selects"];
  return std::pair(arms[0].value_or(a), arms[1].value_or(b));
}

// Rule (boundary point of a one-sided guard): select(p, A, B) with p = (x <= c) for a
// finite x whose lower end is c (storage_range), or p = (c <= x) with upper end c: where p holds, x = c. If B
// with x replaced by the constant c (rewrite_arm, partial replacement allowed) is A itself, then B = A on p's
// region and select(p, A, B) = B everywhere; e.g. select(v <= 0, 0, field(v) + [frac(v) != 0]) for v >= 0 whose
// encoding has a clear sign bit (the encoding of v = 0 is then +0, 0). Exact. O(64) per such Select.
inline auto Arena::boundary_point_select(Id p, Id a, Id b) -> std::optional<Id> {
  const auto &pn = nodes[p];
  if (pn.op != "compare" || pn.tag != "le" || value(b)) return {};
  const auto cp = compared_with_constant(p);
  if (!cp) return {};
  const Id x = cp->first;
  const Q c = cp->second;
  if (!nodes[x].facts.finite) return {};
  const auto [lo, hi] = storage_range(x);
  const bool at_lower = pn.args[0] == x && lo && *lo == c, at_upper = pn.args[1] == x && hi && *hi == c;
  if (!at_lower && !at_upper) return {};
  const Id point = constant(c);
  const auto rewritten = rewrite_arm(b, [&](Id n) -> std::optional<Id> {
    if (n == x) return point;
    return {};
  }, true);
  if (!rewritten || *rewritten != a) return {};
  ++stats["boundary_point_selects"];
  return b;
}

// Rule (canonical indicator of a sum term): a comparison r = (x ne y), (x ge y) or (x gt y)
// of finite operands used as a number in a sum is 1 exactly where its complementary comparison q (eq/lt/le) fails,
// so r = select(q, 0, 1), the spelling a Select has after the polarity rule. So field + [frac != 0] and the
// ceiling's field + select([frac == 0], 0, 1) become one sum. (A scaled Select select(q, 0, k) keeps its spelling
// here, since other rules read sums as they are; the scalar normal form reads it as k * select(q, 0, 1),
// ExponentialPolynomial::scaled_indicator.) Exact
// (pointwise equal values). Returns (indicator, coefficient) for the term, nullopt when it is not such a term. O(1).
inline auto Arena::indicator_term(Id n) -> std::optional<std::pair<Id, Q>> {
  const auto &t = nodes[n];
  if (t.op == "compare" && t.args.size() == 2 && t.data.empty() && (t.tag == "ne" || t.tag == "ge" || t.tag == "gt") &&
      nodes[t.args[0]].facts.finite && nodes[t.args[1]].facts.finite) {
    const Id x = t.args[0], y = t.args[1];
    const Id q = compare(t.tag == "ne" ? "eq" : t.tag == "ge" ? "lt" : "le", x, y);
    const Id s = nodes[q].op == "compare" ? indicator_select(q) : select(q, zero, one, true);
    if (const auto v = value(s)) return std::pair(one, *v);
    return std::pair(s, Q(1));
  }
  return {};
}

// The least nonzero magnitude of x: a constant m > 0 such that every value of x is 0 or has |x| >= m. A typed
// floating input read is an element of its storage type, so its least subnormal (f16 2^-24, bf16 2^-133, f32
// 2^-149, f64 2^-1074, e4m3 2^-9, e5m2 2^-16); an absolute value keeps it; a product k * x_1 * ... * x_n is
// |k| m_1 ... m_n (nonzero only when every factor is); a maximum, a Max fold with count > 0 and a Select take one
// of their operands, so the least of the operands' (zero and -infinity operands aside: a zero result is
// allowed, -infinity is not finite). A nonzero constant is its magnitude. Anything else: none. Memoized per node
// (least_nonzero_magnitude_cache), depth at most 64. O(nodes of the shells).
inline auto Arena::least_nonzero_magnitude(Id x, unsigned depth) const -> std::optional<Q> {
  const auto &n = nodes[x];
  if (const auto v = value(x)) {
    if (*v == 0) return {};
    return *v < 0 ? Q(-*v) : *v;
  }
  if (auto it = least_nonzero_magnitude_cache.find(x); it != least_nonzero_magnitude_cache.end()) return it->second;
  if (depth >= 64) return {};
  const std::optional<Q> result = [&]() -> std::optional<Q> {
    if (n.op == "read" && n.facts.finite) {
      const std::string_view tag = n.tag;
      if (tag.find("\nreal:") == std::string_view::npos) return {};
      const std::string_view type = tag.substr(tag.rfind(':') + 1);
      const auto format = float_format(type);
      if (!format) return {};
      return Q(1, pow2(least_subnormal_exponent(*format)));
    }
    if (n.op == "abs" && n.args.size() == 1) return least_nonzero_magnitude(n.args[0], depth + 1);
    if (n.op == "mul" && n.data.size() == 1 && n.data[0] != 0 && !n.args.empty()) {
      Q m = n.data[0] < 0 ? Q(-n.data[0]) : n.data[0];
      for (Id y : n.args) {
        const auto f = least_nonzero_magnitude(y, depth + 1);
        if (!f) return {};
        m *= *f;
      }
      return m;
    }
    std::vector<Id> operands;
    if (n.op == "max") operands = n.args;
    else if (n.op == "fold" && n.tag == "Max" && n.args.size() == 2 && n.data.size() == 2 && n.data[1] > 0) operands = n.args;
    else if (n.op == "select" && n.args.size() == 3) operands = {n.args[1], n.args[2]};
    else return {};
    std::optional<Q> least;
    for (Id y : operands) {
      if (nodes[y].op == "infinity" && nodes[y].data.size() == 1 && nodes[y].data[0] < 0) continue;
      if (const auto v = value(y); v && *v == 0) continue;
      const auto f = least_nonzero_magnitude(y, depth + 1);
      if (!f) return {};
      if (!least || *f < *least) least = f;
    }
    return least;
  }();
  least_nonzero_magnitude_cache.emplace(x, result);
  return result;
}

} // namespace rg
