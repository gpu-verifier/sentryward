#pragma once
#include "linear_reduction_pattern.hpp"

namespace rg {

// ---- Rewritten reference targets (the last two routes of prove()) -----------------------------------
// Both routes rewrite reference Calls at linear positions of the compared reference value (the positions
// collect_targets reads: through add, add_raw and mul from the root) into other Calls of exactly the same
// value, and prove the rewritten reference against the unchanged optimized value by the ordinary route
// (direct). The proof is of the rewritten reference R' = optimized, and R = R' is an identity of finite
// sums, so the returned proof replaces the original reference, as every other route's does.
//
// The reduction vocabulary of the family (active specs, reference binders, the optimized side's
// normalization cache and its vocabulary) is restored when a route ends (Checker::VocabularyScope), so a later
// route and a later family see exactly the vocabulary they saw without it. Registered specs and interned
// nodes remain (as for every route that registers a Call).

// Instance memos of one rewritten-reference attempt. The attempt (the construction of its rewritten
// Calls and its direct()) runs with empty body-instance and read-anchor memos (Checker::body_instance_cache, Checker::read_anchor_matches); when it ends,
// the comparison's own memos are restored. The entries the attempt built are kept (merged in) only when the
// attempt proved its family; a declined attempt's entries are dropped. Both are pure memos (a hit returns what
// the computation returns: instantiate_body caches only call-free successful constructions of immutable
// template and capture ids; the read-anchor matches are keyed by their complete inputs), so no result can
// change; a dropped or hidden entry is only recomputed. This bounds memory: these routes register part specs
// whose patterns carry many slots, and the instances of declined attempts, keyed by complete capture tuples,
// would otherwise accumulate. Cost: O(1) per attempt (moves), plus
// O(entries built) to merge after a proof (node splicing, no copies).
struct LinearReductionAttemptMemos {
  Checker &c;
  decltype(Checker::body_instance_cache) bodies;
  decltype(Checker::read_anchor_matches) anchors;
  bool keep = false;
  explicit LinearReductionAttemptMemos(Checker &checker)
      : c(checker), bodies(std::move(c.body_instance_cache)), anchors(std::move(c.read_anchor_matches)) {
    c.body_instance_cache.clear(); c.read_anchor_matches.clear();
  }
  ~LinearReductionAttemptMemos() {
    if (keep) { bodies.merge(c.body_instance_cache); anchors.merge(c.read_anchor_matches); }
    c.body_instance_cache = std::move(bodies); c.read_anchor_matches = std::move(anchors);
  }
  LinearReductionAttemptMemos(const LinearReductionAttemptMemos &) = delete;
  LinearReductionAttemptMemos &operator=(const LinearReductionAttemptMemos &) = delete;
};

// The reference Calls at linear positions (collect_targets' scan), in first-visit order. Bounded by the
// pattern's node budget (tick).
inline auto LinearReductionPattern::linear_reference_calls(Id reference) -> std::vector<Id> {
  std::vector<Id> calls, todo{reference};
  std::unordered_set<Id> seen;
  while (!todo.empty()) {
    tick(); const Id id = todo.back(); todo.pop_back();
    if (!seen.insert(id).second) continue;
    const auto &n = arena.nodes[id];
    if (n.op == "call") calls.push_back(id);
    else if (n.op == "add" || n.op == "add_raw" || n.op == "mul") todo.insert(todo.end(), n.args.begin(), n.args.end());
  }
  return calls;
}

// root with every Call of `replacement` replaced by its value (Calls are leaves, as in expand_targets).
inline auto LinearReductionPattern::replace_calls(Id root, const std::map<Id, Id> &replacement) -> Id {
  using Step = Checker::RebuildStep;
  return checker.rebuild_bottom_up(root, [&] { tick(); return true; }, [&](Id id) {
    if (arena.nodes[id].op != "call") return Step{};
    const auto it = replacement.find(id);
    return Step::to(it == replacement.end() ? id : it->second);
  });
}

// ---- Rule (flattened product domain) ---------------------------------------------------------------
// A reference Call T = Sum_{j<J} C(a(j)) whose summand is a bare Call of a Sum spec C of count I (its
// spec's pattern is a Call whose arguments a(j) depend on T's own reduction coordinate j) is the Sum over
// the product domain {(j, i) : j < J, i < I} of C's summand g(a(j), i). With K = I j + i (mixed radix;
// K -> (idiv(K, I), imod(K, I)) is a bijection of [0, J I) onto that domain),
//   T = Sum_{K < J I} g(a(idiv(K, I)), imod(K, I)) =: F,
// a reindexing of a finite sum (sums are real sums here, as in every reduction rule of this matcher).
// F is registered as an ordinary Sum Call (Checker::reg of that body over a fresh coordinate K) and T is
// replaced by F in the reference. A term then matches F at index K = I j + i in either of two exact ways:
//  - the ordinary matcher on F's spec (match), or
//  - (product_domain_match) the term matches C's summand g at index i with arguments p (Checker::match_term,
//    the ordinary exact body match), and p = a(j) for an integer j read from one argument whose pattern is
//    T's coordinate slot or an affine slot of it, with every argument of C instantiated at j equal to p
//    (node equality); i and j are integers whose bounds lie in [0, I) and [0, J). Then idiv(K, I) = j and
//    imod(K, I) = i, so the term is coefficient * F's summand at K.
// The ordinary coverage check then decides exact multiplicity-one coverage of [0, J I), and the final
// exact comparison of the rewritten reference with the kernel value decides as for every route.
// Cost: one register_reduction() per eligible Call per attempt (pattern of the instantiated body); per term one cached
// match_term of C plus O(arguments) instantiations per match.
inline auto LinearReductionPattern::product_domain(Id call) -> std::optional<ProductDomain> {
  const auto &n = arena.nodes[call];
  if (n.op != "call" || n.data.size() != 1 || n.data[0].denominator() != 1 || n.data[0] < 0 ||
      n.data[0] >= Q(checker.specs.size())) return {};
  const Id outer_sid = n.data[0].numerator().convert_to<Id>();
  const Spec &outer = checker.specs[outer_sid];
  if (outer.maximum || !outer.facts.finite || outer.count <= 0 || n.args.size() + 1 != outer.slots ||
      !checker.literal_binder_free(outer_sid)) return {};
  const auto &p = checker.patterns.nodes[outer.pattern];
  if (p.op != "call" || p.data.size() != 1 || p.data[0].denominator() != 1 || p.data[0] < 0 ||
      p.data[0] >= Q(checker.specs.size())) return {};
  const Id inner_sid = p.data[0].numerator().convert_to<Id>();
  const Spec &inner = checker.specs[inner_sid];
  if (inner.maximum || !inner.facts.finite || inner.count <= 0 || p.args.size() + 1 != inner.slots ||
      !checker.literal_binder_free(inner_sid)) return {};
  // T's coordinate must reach C's arguments through a slot or an affine slot of it (the argument j is
  // read from); otherwise the domain is no product of this shape.
  bool reachable = false;
  for (Id x : p.args) {
    const auto &arg = checker.patterns.nodes[x];
    if ((arg.op == "slot" || arg.op == "affine_slot") && !arg.data.empty() && arg.data[0] == Q(outer.axis) &&
        (arg.op == "slot" || (arg.data.size() == 3 && arg.data[1] != 0))) reachable = true;
  }
  if (!reachable) return {};
  // Range-based coverage: the flattened count stays a small integer.
  const Z count = outer.count * inner.count;
  if (count > Z(1) << 40) return {};
  return ProductDomain{outer_sid, inner_sid, outer.pattern, std::vector<Id>(n.args.begin(), n.args.end()),
                       outer.count, inner.count};
}

inline auto LinearReductionPattern::product_domain_call(const ProductDomain &d) -> Id {
  const Spec &inner = checker.specs[d.inner_sid];
  const Z count = d.outer_count * d.inner_count;
  const Id k = arena.var("linear-reduction-product-domain:" + std::to_string(d.outer_sid), 0, Q(count - 1));
  const Id j = arena.idiv(k, d.inner_count), i = arena.imod(k, d.inner_count);
  const auto outer_capture = capture(Target{d.outer_sid, d.outer_parameters}, j);
  std::vector<Id> inner_capture(inner.slots, invalid);
  const auto &p = checker.patterns.nodes[d.call_pattern];
  const std::vector<Id> arguments = p.args;
  for (size_t slot = 0, q = 0; slot < inner.slots; ++slot) {
    if (slot == inner.axis) { inner_capture[slot] = i; continue; }
    const Id value = checker.instantiate_body(arguments[q++], outer_capture);
    if (value == invalid) return invalid;
    inner_capture[slot] = value;
  }
  const Id body = checker.instantiate_body(inner.pattern, inner_capture);
  if (body != invalid && arena.nodes[body].facts.finite && arena.depends(body, k)) return checker.register_reduction(body, k, count);
  // The instantiated summand needs reads the Arena does not hold (instantiate_body never invents an opaque read):
  // the same summand as a pattern (product_domain_pattern), registered directly.
  const Id pattern = product_domain_pattern(d);
  if (pattern == invalid) return invalid;
  const Spec &outer = checker.specs[d.outer_sid];
  // F's summand at K is C's summand at (a(idiv(K, I)), imod(K, I)): its Facts are C's, valid where C's arguments are
  // inside C's domains, i.e. (T's Facts were derived from C's Call at a(j)) where T's arguments are inside T's domains.
  if (!outer.facts.finite || !inner.facts.finite) return invalid;
  const Id sid = checker.intern_spec(pattern, outer.slots, outer.axis, count, inner.facts, false, outer.domains);
  checker.active_specs.insert(sid);
  return checker.call(sid, d.outer_parameters);
}

// F's summand as a pattern over T's slots (T's coordinate slot is K): C's summand pattern with C's coordinate slot
// replaced by i = imod(K, I) and each other slot by T's argument pattern with T's coordinate slot replaced by
// j = idiv(K, I). Slot-indexed nodes become the general nodes of the same value (derived_coordinate on K, add, idiv,
// imod), which instantiate_body evaluates with the Arena's own constructors; every other node is rebuilt with its
// operands replaced. invalid for a node kind with slot indices this does not know.
inline auto LinearReductionPattern::product_domain_pattern(const ProductDomain &d) -> Id {
  Arena &p = checker.patterns;
  const Spec &outer = checker.specs[d.outer_sid], &inner = checker.specs[d.inner_sid];
  const Z count = d.outer_count * d.inner_count;
  const Q axis(outer.axis);
  const auto relation = [&](int step) {
    return p.intern("derived_coordinate", {}, {axis, Q(1), Q(0), Q(0), Q(count - 1), Q(step), Q(d.inner_count)});
  };
  const Id j = relation(0), i = relation(1), one = p.intern("const", {}, {Q(1)});
  const auto integral = [](const std::vector<Q> &data) {
    return std::all_of(data.begin(), data.end(), [](const Q &q) { return q.denominator() == 1; });
  };
  // c * x + o as a pattern (x a pattern node).
  const auto affine = [&](Id x, const Q &c, const Q &o) {
    return o == 0 ? p.intern("add", {x}, {c}) : p.intern("add", {x, one}, {c, o});
  };
  // Rebuilds `root` with slot q replaced by slot_value(q) (the coordinate slot by `coordinate`).
  const auto substitute = [&](Id root, size_t coordinate_slot, Id coordinate, auto &&slot_value) -> Id {
    std::unordered_map<Id, Id> memo;
    bool ok = true;
    std::function<Id(Id)> visit = [&](Id id) -> Id {
      arena.check();
      if (!ok) return invalid;
      if (auto it = memo.find(id); it != memo.end()) return it->second;
      if (sentryward::work_bounds::Over(memo.size(), size_t(4096))) { ok = false; return invalid; }
      const Node n = p.nodes[id];
      const auto index = [&](size_t k) -> std::optional<size_t> {
        if (k >= n.data.size() || n.data[k].denominator() != 1 || n.data[k] < 0 || n.data[k] > 1024) return {};
        return n.data[k].numerator().convert_to<size_t>();
      };
      const auto value_of = [&](size_t q) { return q == coordinate_slot ? coordinate : slot_value(q); };
      Id out = invalid;
      if (n.op == "slot") {
        if (auto q = index(0)) out = value_of(*q);
      } else if (n.op == "affine_slot" && n.data.size() == 3 && integral(n.data)) {
        if (auto q = index(0)) if (Id x = value_of(*q); x != invalid) out = affine(x, n.data[1], n.data[2]);
      } else if (n.op == "affine_param" && n.data.size() == 3 && integral(n.data)) {
        auto q = index(0), r = index(1);
        if (q && r) {
          const Id x = value_of(*q), residual = value_of(*r);
          if (x != invalid && residual != invalid) out = p.intern("add", {x, residual}, {n.data[2], Q(1)});
        }
      } else if (n.op == "derived_coordinate" && n.data.size() >= 5 && n.data.size() % 2 == 1 && integral(n.data)) {
        if (auto q = index(0)) if (Id x = value_of(*q); x != invalid) {
          out = affine(x, n.data[1], n.data[2]);
          for (size_t step = 5; step < n.data.size(); step += 2) {
            if (n.data[step + 1] <= 0) { out = invalid; break; }
            out = p.intern(n.data[step] == 0 ? "idiv" : "imod", {out}, {n.data[step + 1]});
          }
        }
      } else if (n.op == "coordinate_sum" && n.data.size() == n.args.size() + 3 && integral(n.data)) {
        std::vector<Id> terms; std::vector<Q> coefficients;
        bool fine = true;
        for (size_t k = 0; k < n.args.size() && fine; ++k) {
          const Id x = visit(n.args[k]);
          fine = x != invalid; terms.push_back(x); coefficients.push_back(n.data[3 + k]);
        }
        if (fine && n.data[1] >= 0) {
          auto r = index(1); const Id residual = r ? value_of(*r) : invalid;
          fine = residual != invalid; terms.push_back(residual); coefficients.push_back(Q(1));
        }
        if (fine && n.data[2] != 0) { terms.push_back(one); coefficients.push_back(n.data[2]); }
        if (fine) out = p.intern("add", std::move(terms), std::move(coefficients));
      } else if (n.op.rfind("definition_", 0) == 0) {
        out = invalid;
      } else {
        std::vector<Id> args;
        bool fine = true;
        for (Id child : n.args) { const Id x = visit(child); fine &= x != invalid; args.push_back(x); }
        if (fine) out = p.intern(n.op, std::move(args), n.data, n.tag);
      }
      if (out == invalid) ok = false;
      memo.emplace(id, out);
      return out;
    };
    const Id result = visit(root);
    return ok ? result : invalid;
  };
  const auto &call = p.nodes[d.call_pattern];
  const std::vector<Id> arguments = call.args;
  // T's argument patterns over F's slots: T's coordinate slot is j; T's other slots stay (F's parameters are T's).
  std::vector<Id> substituted;
  for (Id argument : arguments) {
    const Id x = substitute(argument, outer.axis, j, [&](size_t q) { return p.intern("slot", {}, {Q(q)}); });
    if (x == invalid) return invalid;
    substituted.push_back(x);
  }
  // C's summand: C's coordinate slot is i, C's slot q its argument (C's arguments skip its coordinate slot).
  return substitute(inner.pattern, inner.axis, i, [&](size_t q) -> Id {
    if (q == inner.axis || q >= inner.slots) return invalid;
    const size_t position = q < inner.axis ? q : q - 1;
    return position < substituted.size() ? substituted[position] : invalid;
  });
}

// The two-phase scan of product_domain_anchors and product_domain_indices. (1) The reads of the summand pattern
// `pattern` (at most 4096 nodes): collect(read, c, positions) records the coordinate position (read tag, arity, c)
// -> (scale, offset) of the read's coordinate c. (2) The reads of `value` outside Fold bodies (at most 4096 nodes):
// each coordinate at a recorded position proposes propose(coordinate, scale, offset), deduplicated, at most `limit`
// values. tick() before every pop; past 4096 seen nodes the scans keep popping without visiting.
template <class Offset, class Tick, class Collect, class Propose>
std::vector<Id> read_position_proposals(const Arena &patterns, const Arena &a, Id pattern, Id value, size_t limit,
                                        Tick &&tick, Collect &&collect, Propose &&propose) {
  std::map<std::tuple<std::string, size_t, size_t>, std::pair<Q, Offset>> positions;
  {
    std::vector<Id> todo{pattern}; std::unordered_set<Id> seen;
    while (!todo.empty()) {
      tick(); const Id id = todo.back(); todo.pop_back();
      if (!seen.insert(id).second || seen.size() > 4096) continue;
      const auto &n = patterns.nodes[id];
      if (n.op == "read")
        for (size_t c = 0; c < n.args.size(); ++c) collect(n, c, positions);
      todo.insert(todo.end(), n.args.begin(), n.args.end());
    }
  }
  std::vector<Id> values;
  if (positions.empty()) return values;
  std::vector<Id> todo{value}; std::unordered_set<Id> seen;
  while (!todo.empty() && values.size() < limit) {
    tick(); const Id id = todo.back(); todo.pop_back();
    if (!seen.insert(id).second || seen.size() > 4096) continue;
    const auto &n = a.nodes[id];
    if (n.op == "fold") continue;
    if (n.op == "read")
      for (size_t c = 0; c < n.args.size() && values.size() < limit; ++c) {
        const auto it = positions.find(std::tuple(n.tag, n.args.size(), c));
        if (it == positions.end()) continue;
        const auto &[scale, offset] = it->second;
        const Id proposed = propose(n.args[c], scale, offset);
        if (std::find(values.begin(), values.end(), proposed) == values.end()) values.push_back(proposed);
      }
    const std::vector<Id> args = n.args;
    todo.insert(todo.end(), args.begin(), args.end());
  }
  return values;
}

// Values of T's coordinate j that a term proposes (anchors): for each input read of C's summand pattern with a
// coordinate that is C's slot q whose argument pattern is T's coordinate slot (j) or an affine slot of it
// (c j + o), the term's reads of the same object and arity give j = (coordinate - o) / c at that position.
// Proposals only: every one is checked by the exact match below. At most max_product_anchors values; the term is
// scanned outside Fold bodies, at most 4096 nodes.
inline auto LinearReductionPattern::product_domain_anchors(const ProductDomain &d, Id value) -> std::vector<Id> {
  const Arena &p = checker.patterns;
  const Spec &outer = checker.specs[d.outer_sid], &inner = checker.specs[d.inner_sid];
  const std::vector<Id> arguments = p.nodes[d.call_pattern].args;
  // (read tag, arity, position) -> (c, o) of C's coordinate there as c j + o.
  using Positions = std::map<std::tuple<std::string, size_t, size_t>, std::pair<Q, Q>>;
  return read_position_proposals<Q>(p, arena, inner.pattern, value, max_product_anchors, [&] { tick(); },
      [&](const Node &n, size_t c, Positions &positions) {
        const auto &x = p.nodes[n.args[c]];
        if (x.op != "slot" || x.data.size() != 1 || x.data[0].denominator() != 1 || x.data[0] < 0) return;
        const size_t q = x.data[0].numerator().convert_to<size_t>();
        if (q == inner.axis || q >= inner.slots) return;
        const size_t position = q < inner.axis ? q : q - 1;
        if (position >= arguments.size()) return;
        const auto &arg = p.nodes[arguments[position]];
        if (arg.data.empty() || arg.data[0] != Q(outer.axis)) return;
        if (arg.op == "slot") positions.emplace(std::tuple(n.tag, n.args.size(), c), std::pair(Q(1), Q(0)));
        else if (arg.op == "affine_slot" && arg.data.size() == 3 && arg.data[1] != 0)
          positions.emplace(std::tuple(n.tag, n.args.size(), c), std::pair(arg.data[1], arg.data[2]));
      },
      [&](Id coordinate, const Q &scale, const Q &offset) {
        return arena.mul({arena.constant(1 / scale), arena.add({coordinate, arena.constant(-offset)})});
      });
}

// Values of C's index i that a term proposes at fixed arguments p of C: for each input read of C's summand pattern
// with a coordinate c i + o (a slot, an affine slot or an affine parameter of C's coordinate; o read from p), the
// term's reads of the same object and arity give i = (coordinate - o) / c. Proposals only: each is checked by the
// exact body equality in product_domain_match. At most max_product_anchors values; the term is scanned outside
// Fold bodies, at most 4096 nodes.
inline auto LinearReductionPattern::product_domain_indices(const ProductDomain &d, Id value,
                                                           const std::vector<Id> &parameters) -> std::vector<Id> {
  const Arena &p = checker.patterns;
  const Spec &inner = checker.specs[d.inner_sid];
  const auto parameter = [&](const Q &slot) -> Id {
    if (slot.denominator() != 1 || slot < 0 || slot >= Q(inner.slots) || slot == Q(inner.axis)) return invalid;
    const size_t q = slot.numerator().convert_to<size_t>();
    const size_t position = q < inner.axis ? q : q - 1;
    return position < parameters.size() ? parameters[position] : invalid;
  };
  // (read tag, arity, position) -> (c, o) of the coordinate there as c i + o.
  using Positions = std::map<std::tuple<std::string, size_t, size_t>, std::pair<Q, Id>>;
  return read_position_proposals<Id>(p, arena, inner.pattern, value, max_product_anchors, [&] { tick(); },
      [&](const Node &n, size_t c, Positions &positions) {
        const auto &x = p.nodes[n.args[c]];
        if (x.data.empty() || x.data[0] != Q(inner.axis)) return;
        const auto key = std::tuple(n.tag, n.args.size(), c);
        if (x.op == "slot" && x.data.size() == 1) positions.emplace(key, std::pair(Q(1), arena.zero));
        else if (x.op == "affine_slot" && x.data.size() == 3 && x.data[1] != 0)
          positions.emplace(key, std::pair(x.data[1], arena.constant(x.data[2])));
        else if (x.op == "affine_param" && x.data.size() == 3 && x.data[2] != 0)
          if (const Id o = parameter(x.data[1]); o != invalid) positions.emplace(key, std::pair(x.data[2], o));
      },
      [&](Id coordinate, const Q &scale, Id offset) {
        return arena.mul({arena.constant(1 / scale), arena.add({coordinate, arena.neg(offset)})});
      });
}

inline auto LinearReductionPattern::product_domain_match(Id value) -> std::optional<Candidate> {
  const auto &n = arena.nodes[value];
  if (!n.facts.finite) return {};
  std::optional<Candidate> best; bool ambiguous = false;
  const auto within = [&](Id x, const Z &count) {
    const auto &b = arena.nodes[x].bounds;
    return b && b->first >= 0 && b->second <= Q(count - 1) && CoordinateRelations::integer(arena, x);
  };
  for (size_t t = 0; t < targets.size(); ++t) {
    const auto it = product_domains.find(targets[t].sid);
    if (it == product_domains.end()) continue;
    const ProductDomain &d = it->second;
    const Spec &outer = checker.specs[d.outer_sid], &inner = checker.specs[d.inner_sid];
    const auto &ip = checker.patterns.nodes[inner.pattern];
    const size_t specificity = ip.op == "mul" ? ip.args.size() : 1;
    const std::vector<Id> arguments = checker.patterns.nodes[d.call_pattern].args;
    const Target outer_target{d.outer_sid, d.outer_parameters};
    const auto accept = [&](Id j, const Checker::Match &m) {
      if (!within(j, d.outer_count) || !within(m.index, d.inner_count) || !arena.nodes[m.coef].facts.finite) return;
      const Id index = arena.add({arena.mul({arena.constant(Q(d.inner_count)), j}), m.index});
      Candidate c{t, specificity, index, m.coef};
      if (!best || c.specificity > best->specificity) { best = c; ambiguous = false; }
      else if (c.specificity == best->specificity &&
               std::tie(c.target, c.index, c.coefficient) != std::tie(best->target, best->index, best->coefficient))
        ambiguous = true;
    };
    // C's arguments at T's coordinate j (instantiated argument patterns).
    const auto arguments_at = [&](Id j) {
      std::vector<Id> values;
      const auto cap = capture(outer_target, j);
      for (Id argument : arguments) {
        const Id v = checker.instantiate_body(argument, cap);
        if (v == invalid) return std::vector<Id>{};
        values.push_back(v);
      }
      return values;
    };
    // (1) Anchored: C's arguments fixed at each proposed j, then the exact match of C's summand.
    for (Id j : product_domain_anchors(d, value)) {
      tick();
      if (!within(j, d.outer_count)) continue;
      const std::vector<Id> parameters = arguments_at(j);
      if (parameters.size() != arguments.size()) continue;
      const std::vector<Checker::Match> matches = checker.match_term(d.inner_sid, value, parameters);
      for (const auto &m : matches) if (m.params == parameters) accept(j, m);
      if (!matches.empty()) continue;
      // (1b) The same, where the matcher captured no index: C's index i proposed by the term's reads
      // (product_domain_indices), and the term equal to C's summand instantiated at (a(j), i) by the exact
      // scalar engine (the body proof every match makes), coefficient 1.
      for (Id i : product_domain_indices(d, value, parameters)) {
        tick();
        if (!within(i, d.inner_count)) continue;
        std::vector<Id> cap(inner.slots, invalid);
        for (size_t slot = 0, q = 0; slot < inner.slots; ++slot) cap[slot] = slot == inner.axis ? i : parameters[q++];
        const Id body = checker.instantiate_body(inner.pattern, cap);
        if (body == invalid || !arena.nodes[body].facts.finite) continue;
        if (body != value && !checker.scalar.equal(value, body)) continue;
        ++arena.stats["linear_reduction_product_domain_index_proofs"];
        accept(j, Checker::Match{parameters, i, arena.one});
      }
    }
    if (best && best->target == t) continue;
    // (2) Free: the exact match of C's summand with its arguments captured, then j read from an argument that is
    // T's coordinate (or an affine slot of it), with every argument of C at j equal to the captured one.
    const std::vector<Checker::Match> matches = checker.match_term(d.inner_sid, value);
    for (const auto &m : matches) {
      tick();
      if (m.params.size() != arguments.size()) continue;
      Id j = invalid;
      for (size_t q = 0; q < arguments.size() && j == invalid; ++q) {
        const auto &arg = checker.patterns.nodes[arguments[q]];
        if (arg.data.empty() || arg.data[0] != Q(outer.axis)) continue;
        if (arg.op == "slot") j = m.params[q];
        else if (arg.op == "affine_slot" && arg.data.size() == 3 && arg.data[1] != 0)
          j = arena.mul({arena.constant(1 / arg.data[1]), arena.add({m.params[q], arena.constant(-arg.data[2])})});
      }
      if (j == invalid || !within(j, d.outer_count) || arguments_at(j) != m.params) continue;
      accept(j, m);
    }
  }
  if (ambiguous) { ++arena.stats["linear_reduction_product_domain_ambiguous_terms"]; return {}; }
  if (best) ++arena.stats["linear_reduction_product_domain_matches"];
  return best;
}

inline auto LinearReductionPattern::product_domain_attempt(Id reference, Id kernel) -> std::optional<LinearReductionProof> {
  std::vector<std::pair<Id, ProductDomain>> eligible;
  try {
    visits = 0;
    for (Id call : linear_reference_calls(reference))
      if (auto d = product_domain(call)) eligible.emplace_back(call, std::move(*d));
  } catch (const Miss &) { return {}; }
  if (eligible.empty()) return {};
  Checker::VocabularyScope vocabulary(checker);
  LinearReductionAttemptMemos memos(checker);
  struct Clear { std::map<Id, ProductDomain> &m; ~Clear() { m.clear(); } } clear{product_domains};
  std::map<Id, Id> replacement;
  Id rewritten = invalid;
  try {
    for (const auto &[call, d] : eligible) {
      const Id flat = product_domain_call(d);
      const auto &f = arena.nodes[flat == invalid ? call : flat];
      if (flat == invalid || f.op != "call" || f.data.size() != 1) continue;
      replacement.emplace(call, flat);
      product_domains.emplace(f.data[0].numerator().convert_to<Id>(), d);
    }
    if (replacement.empty()) return {};
    visits = 0;
    rewritten = replace_calls(reference, replacement);
  } catch (const Miss &) { return {}; } catch (const Unsupported &) { return {}; }
  if (rewritten == reference) return {};
  ++arena.stats["linear_reduction_product_domain_attempts"];
  FlagScope corrections(multiplicity_closures, true);
  auto result = direct(rewritten, kernel);
  if (!result) return {};
  memos.keep = true;
  ++arena.stats["linear_reduction_product_domain_proofs"];
  result->replacement = reference;
  result->receipt["route"] = "product_domain";
  result->receipt["product_domains"] = replacement.size();
  return result;
}

// ---- Rule (split of a summand with a sum factor) ----------------------------------------------------
// A reference Call T = Sum_{r<N} s(r) whose summand is s = select(m, 0, X) or X (either arm order of the
// zero), where X is a product with exactly one factor that is a sum, X = c * (sum_k d_k u_k) * E, is
//   T = sum_k Sum_{r<N} select(m, 0, c d_k u_k E)        (at most split_terms parts)
// by distributivity and the linearity of a finite sum: select(m, 0, x + y) = select(m, 0, x) +
// select(m, 0, y) for every m (both sides are 0 where the zero arm is chosen). Each part is registered as
// an ordinary Sum Call over the same coordinate and count (Checker::reg) and T is replaced by their sum.
// Each part is then closed (or not) by the ordinary matcher and coverage check, and the final exact
// comparison decides as for every route. Cost: per eligible Call one instantiation of its summand and at most
// split_terms register_reduction() calls.
inline auto LinearReductionPattern::summand_split_call(Id call) -> Id {
  const auto &n = arena.nodes[call];
  if (n.op != "call" || n.data.size() != 1 || n.data[0].denominator() != 1 || n.data[0] < 0 ||
      n.data[0] >= Q(checker.specs.size())) return invalid;
  const Id sid = n.data[0].numerator().convert_to<Id>();
  const Spec &spec = checker.specs[sid];
  if (spec.maximum || !spec.facts.finite || spec.count <= 0 || n.args.size() + 1 != spec.slots ||
      !checker.literal_binder_free(sid)) return invalid;
  // Cheap shape test on the pattern before any instantiation.
  const auto product_with_sum = [](const Arena &arena, Id x) {
    const auto &m = arena.nodes[x];
    if (m.op != "mul" || m.args.size() < 2 || m.args.size() > 16) return false;
    size_t sums = 0;
    for (Id f : m.args) sums += arena.nodes[f].op == "add";
    return sums == 1;
  };
  const auto &p = checker.patterns.nodes[spec.pattern];
  const auto zero_arm = [](const Arena &arena, Id x) {
    const auto v = arena.value(x); return v && *v == 0;
  };
  bool shaped = product_with_sum(checker.patterns, spec.pattern);
  if (!shaped && p.op == "select" && p.args.size() == 3)
    shaped = (zero_arm(checker.patterns, p.args[1]) && product_with_sum(checker.patterns, p.args[2])) ||
             (zero_arm(checker.patterns, p.args[2]) && product_with_sum(checker.patterns, p.args[1]));
  if (!shaped) return invalid;
  const Id r = arena.var("linear-reduction-summand-split:" + std::to_string(sid), 0, Q(spec.count - 1));
  const auto cap = capture(Target{sid, std::vector<Id>(n.args.begin(), n.args.end())}, r);
  Id body = checker.instantiate_body(spec.pattern, cap);
  // Reads at the fresh coordinate r are not held by the Arena (instantiate_body never invents an opaque read):
  // the summand built by construct_body (typed real reads by the importer's read constructor, the call-equality
  // route's own construction), bounded by the structure budget.
  if (body == invalid) { structure = 0; structure_limit = max_structure_nodes; body = construct_body(spec.pattern, cap); }
  if (body == invalid || !arena.nodes[body].facts.finite || !arena.depends(body, r)) return invalid;
  // The body in the Arena: select(m, 0, X), select(m, X, 0) or X.
  Id condition = invalid, product = body; int arm = -1;
  if (const auto &b = arena.nodes[body]; b.op == "select" && b.args.size() == 3) {
    if (b.args[1] == arena.zero) arm = 2; else if (b.args[2] == arena.zero) arm = 1; else return invalid;
    condition = b.args[0]; product = b.args[size_t(arm)];
  }
  const auto &x = arena.nodes[product];
  if (x.op != "mul" || x.data.size() != 1 || x.args.size() < 2 || x.args.size() > 16) return invalid;
  size_t position = x.args.size();
  for (size_t f = 0; f < x.args.size(); ++f)
    if (arena.nodes[x.args[f]].op == "add") {
      if (position != x.args.size()) return invalid;
      position = f;
    }
  if (position == x.args.size()) return invalid;
  const std::vector<std::pair<Id, Q>> terms = arena.terms(x.args[position]);
  if (terms.size() < 2 || terms.size() > split_terms) return invalid;
  const Q scalar = x.data[0];
  std::vector<Id> others;
  for (size_t f = 0; f < x.args.size(); ++f) if (f != position) others.push_back(x.args[f]);
  std::vector<Id> parts;
  for (const auto &[term, coefficient] : terms) {
    std::vector<Id> factors = others;
    factors.push_back(arena.constant(scalar * coefficient));
    factors.push_back(term);
    Id part = arena.mul(std::move(factors));
    if (condition != invalid) part = arm == 2 ? arena.select(condition, arena.zero, part) : arena.select(condition, part, arena.zero);
    if (!arena.nodes[part].facts.finite || !arena.depends(part, r)) return invalid;
    parts.push_back(checker.register_reduction(part, r, spec.count));
  }
  return arena.add(std::move(parts));
}

inline auto LinearReductionPattern::summand_split_attempt(Id reference, Id kernel) -> std::optional<LinearReductionProof> {
  std::vector<Id> calls;
  try { visits = 0; calls = linear_reference_calls(reference); } catch (const Miss &) { return {}; }
  if (calls.empty()) return {};
  Checker::VocabularyScope vocabulary(checker);
  LinearReductionAttemptMemos memos(checker);
  std::map<Id, Id> replacement;
  Id rewritten = invalid;
  try {
    for (Id call : calls)
      if (const Id split = summand_split_call(call); split != invalid) replacement.emplace(call, split);
    if (replacement.empty()) return {};
    visits = 0;
    rewritten = replace_calls(reference, replacement);
  } catch (const Miss &) { return {}; } catch (const Unsupported &) { return {}; }
  if (rewritten == reference) return {};
  ++arena.stats["linear_reduction_summand_split_attempts"];
  FlagScope corrections(multiplicity_closures, true);
  auto result = direct(rewritten, kernel);
  if (!result) return {};
  memos.keep = true;
  ++arena.stats["linear_reduction_summand_split_proofs"];
  result->replacement = reference;
  result->receipt["route"] = "summand_split";
  result->receipt["split_targets"] = replacement.size();
  return result;
}

} // namespace rg
