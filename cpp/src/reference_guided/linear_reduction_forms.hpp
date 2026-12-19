#pragma once
#include "linear_reduction_pattern.hpp"

namespace rg {

// A missing interval can count as a contribution only when the complete
// reference summand has a finite, explicitly zero-valued mask there. Inspect
// only a shallow product/Select shell; the predicate operands have a separate
// small pattern-DAG budget. Unknown bounds are a miss, never a zero proof.
inline auto LinearReductionPattern::zero_on_interval(const Target &target, const Z &lo, const Z &hi) -> bool {
  const Spec &spec = checker.specs[target.sid];
  if (lo >= hi || !spec.facts.finite || spec.maximum || spec.slots > 128 ||
      target.parameters.size() + 1 != spec.slots) return false;
  const auto &root = checker.patterns.nodes[spec.pattern];
  if (root.args.size() > 16) return false;
  std::vector<Id> candidates;
  if (root.op == "select") candidates.push_back(spec.pattern);
  else if (root.op == "mul") candidates = root.args;
  else return false;
  std::vector<Id> cap = capture(target, invalid);
  // A fresh binder is confined to this proof. Its interval is the exact gap,
  // not a widening of an existing binder whose facts may already be used.
  cap[spec.axis] = arena.var("linear-zero-gap:" + std::to_string(target.sid) + ":" +
                        lo.str() + ":" + hi.str(), Q(lo), Q(hi - 1));
  auto is_zero = [&](Id id) {
    const auto &n = checker.patterns.nodes[id];
    if (n.op == "const") return n.data.size() == 1 && n.data[0] == 0;
    if (n.op != "slot" || n.data.size() != 1 || n.data[0].denominator() != 1 ||
        n.data[0] < 0 || n.data[0] >= Q(cap.size())) return false;
    return cap[n.data[0].numerator().convert_to<size_t>()] == arena.zero;
  };
  auto small_predicate_operand = [&](Id id) {
    std::vector<Id> todo{id}; std::unordered_set<Id> seen;
    size_t edges = 0;
    while (!todo.empty()) {
      tick(); Id next = todo.back(); todo.pop_back();
      if (!seen.insert(next).second) continue;
      if (seen.size() > 64) return false;
      const auto &n = checker.patterns.nodes[next];
      if (n.args.size() > 8 || n.args.size() > 128 - edges) return false;
      edges += n.args.size();
      // Integer quotients and remainders by a constant (a block index idiv(k, 64), say) are
      // instantiated by the Arena's own constructors, which bound them exactly.
      if (n.op != "slot" && n.op != "const" && n.op != "var" &&
          n.op != "add" && n.op != "mul" && n.op != "affine_slot" &&
          n.op != "affine_param" && n.op != "idiv" && n.op != "imod") return false;
      todo.insert(todo.end(), n.args.begin(), n.args.end());
    }
    return true;
  };
  for (Id candidate : candidates) {
    tick(); const auto &mask = checker.patterns.nodes[candidate];
    if (mask.op != "select" || mask.args.size() != 3) continue;
    const bool true_zero = is_zero(mask.args[1]), false_zero = is_zero(mask.args[2]);
    if (!true_zero && !false_zero) continue;
    const auto &predicate = checker.patterns.nodes[mask.args[0]];
    // The truth of a small comparison on the gap, if it is decided there.
    const auto decided = [&](Id comparison) -> Id {
      const auto &c = checker.patterns.nodes[comparison];
      if (c.op != "compare" || c.args.size() != 2 ||
          !small_predicate_operand(c.args[0]) || !small_predicate_operand(c.args[1])) return invalid;
      Id lhs = checker.instantiate_body(c.args[0], cap);
      Id rhs = checker.instantiate_body(c.args[1], cap);
      if (lhs == invalid || rhs == invalid) return invalid;
      return arena.compare(c.tag, lhs, rhs);
    };
    // A product condition is 0 on the gap when one of its comparison factors is false there and
    // every factor, instantiated on the gap, is finite: the Select then takes its false arm.
    // (Pattern nodes carry no facts; the instantiated factors do.)
    if (false_zero && predicate.op == "mul" && predicate.args.size() <= 16) {
      const auto factors = predicate.args;
      bool finite = true;
      for (Id factor : factors) {
        const Id value = checker.instantiate_body(factor, cap);
        if (value == invalid || !arena.nodes[value].facts.finite) { finite = false; break; }
      }
      if (!finite) continue;
      for (Id factor : factors)
        if (decided(factor) == arena.zero) {
          ++arena.stats["linear_reduction_zero_gap_product_proofs"];
          return true;
        }
      continue;
    }
    const Id truth = decided(mask.args[0]);
    if (truth == invalid) continue;
    if ((true_zero && truth == arena.one) || (false_zero && truth == arena.zero)) {
      ++arena.stats["linear_reduction_zero_gap_proofs"];
      return true;
    }
  }
  return false;
}

// A target that no complete group closes and whose domain has at most
// instantiated_members members is expanded instead: its call denotes
// sum_k body(k), so the final EP obligation compares these explicit members
// with the optimized contributions one by one, including a member whose
// factor folds to a constant there (exp(0) on a diagonal). Returns that sum,
// or invalid when a member cannot be instantiated. O(count * pattern).
// Rule (small reductions no term matched, `unmatched`): a target none of whose summands any term of
// the optimized value matched (no group at all) is expanded the same way up to max_unmatched_members
// members. Its index map may be one the term matcher cannot invert (a reshape or permute view, i.e.
// an idiv/imod of the reduction coordinate), or a mask may leave only the members whose condition the
// instantiation decides true: a member whose mask is decided false instantiates to 0 (the decided arm
// of its Select) and drops out of the sum. Exact for the same reason: the call denotes the sum of its
// members. Only the bound differs; it is a work bound (one instantiation per member), not a verdict.
inline auto LinearReductionPattern::instantiated_target(const Target &target, bool unmatched) -> Id {
  const Spec &spec = checker.specs[target.sid];
  const Z limit = unmatched ? std::max(Z(budget.instantiated_members), Z(sentryward::work_bounds::RouteBound(max_unmatched_members)))
                            : Z(budget.instantiated_members);
  if (spec.maximum || spec.count <= 0 || (spec.count > limit && (sentryward::work_bounds::Hit(), true)) ||
      !spec.facts.finite || target.parameters.size() + 1 != spec.slots) return invalid;
  std::vector<Id> cap = capture(target, invalid);
  std::vector<Id> terms;
  for (Z k = 0; k < spec.count; ++k) {
    tick(); cap[spec.axis] = arena.constant(Q(k));
    const Id member = checker.instantiate_body(spec.pattern, cap);
    if (unmatched && member == invalid && masked_out(target, k)) { ++arena.stats["linear_reduction_masked_out_members"]; continue; }
    if (member == invalid || !arena.nodes[member].facts.finite) return invalid;
    terms.push_back(member);
  }
  ++arena.stats["linear_reduction_instantiated_targets"];
  return arena.add(std::move(terms));
}

// The reference with each instantiated target call replaced by its sum of
// members: an exact rewrite, since the call denotes that sum. Memoized over
// the reference DAG; operators are rebuilt by the shared reapply.
inline auto LinearReductionPattern::expand_targets(Id root, const std::map<size_t, Id> &members) -> Id {
  std::unordered_map<Id, Id> memo;
  std::vector<std::pair<Id, bool>> todo{{root, false}};
  while (!todo.empty()) {
    tick(); auto [id, ready] = todo.back(); todo.pop_back();
    if (memo.contains(id)) continue;
    const auto &n = arena.nodes[id];
    if (n.op == "call") {
      Id value = id;
      for (const auto &[t, sum] : members) if (target_call(id, targets[t])) value = sum;
      memo.emplace(id, value); continue;
    }
    if (!ready) {
      todo.emplace_back(id, true);
      for (Id child : n.args) if (!memo.contains(child)) todo.emplace_back(child, false);
      continue;
    }
    std::vector<Id> args; args.reserve(n.args.size());
    bool changed = false;
    for (Id child : n.args) { args.push_back(memo.at(child)); changed |= args.back() != child; }
    memo.emplace(id, changed ? checker.reapply(id, args) : id);
  }
  return memo.at(root);
}

// Whether the summand of `target` at index k is 0 by its mask alone: the summand (finite for every slot
// value, spec.facts.finite) is a zero-armed Select, or a product with one, whose condition is a comparison
// or a product of comparisons, and one comparison whose operands are small index terms (slots, constants,
// affine and idiv/imod forms) instantiates to the truth that selects the zero arm. Every factor of such a
// condition is a comparison, a 0/1 value, so the condition is that truth whatever the other factors'
// operands are; they need not be instantiated (their reads may not exist at k). Exact. O(pattern shell).
inline auto LinearReductionPattern::masked_out(const Target &target, const Z &k) -> bool {
  const Spec &spec = checker.specs[target.sid];
  if (!spec.facts.finite || target.parameters.size() + 1 != spec.slots) return false;
  const auto &root = checker.patterns.nodes[spec.pattern];
  std::vector<Id> candidates;
  if (root.op == "select") candidates.push_back(spec.pattern);
  else if (root.op == "mul" && root.args.size() <= 16) candidates = root.args;
  else return false;
  std::vector<Id> cap = capture(target, arena.constant(Q(k)));
  const auto small = [&](Id id) {
    std::vector<Id> todo{id}; std::unordered_set<Id> seen;
    while (!todo.empty()) {
      tick(); const Id next = todo.back(); todo.pop_back();
      if (!seen.insert(next).second) continue;
      if (seen.size() > 64) return false;
      const auto &n = checker.patterns.nodes[next];
      if (n.args.size() > 8) return false;
      if (n.op != "slot" && n.op != "const" && n.op != "var" && n.op != "add" && n.op != "mul" &&
          n.op != "affine_slot" && n.op != "affine_param" && n.op != "idiv" && n.op != "imod") return false;
      todo.insert(todo.end(), n.args.begin(), n.args.end());
    }
    return true;
  };
  const auto truth = [&](Id comparison) -> std::optional<bool> {
    const auto &c = checker.patterns.nodes[comparison];
    if (c.op != "compare" || c.args.size() != 2 || !small(c.args[0]) || !small(c.args[1])) return std::nullopt;
    const Id lhs = checker.instantiate_body(c.args[0], cap), rhs = checker.instantiate_body(c.args[1], cap);
    if (lhs == invalid || rhs == invalid) return std::nullopt;
    const auto v = arena.value(arena.compare(c.tag, lhs, rhs));
    if (!v) return std::nullopt;
    return *v != 0;
  };
  const auto is_zero = [&](Id id) {
    const auto &n = checker.patterns.nodes[id];
    return n.op == "const" && n.data.size() == 1 && n.data[0] == 0;
  };
  for (Id candidate : candidates) {
    tick(); const auto &mask = checker.patterns.nodes[candidate];
    if (mask.op != "select" || mask.args.size() != 3) continue;
    const bool true_zero = is_zero(mask.args[1]), false_zero = is_zero(mask.args[2]);
    const auto &predicate = checker.patterns.nodes[mask.args[0]];
    if (predicate.op == "compare") {
      if (const auto t = truth(mask.args[0]); t && ((*t && true_zero) || (!*t && false_zero))) return true;
      continue;
    }
    // A product of comparisons is 0 when one factor is false (the false arm).
    if (!false_zero || predicate.op != "mul" || predicate.args.size() > 16) continue;
    const auto factors = predicate.args;
    if (!std::all_of(factors.begin(), factors.end(), [&](Id f) { return checker.patterns.nodes[f].op == "compare"; })) continue;
    for (Id factor : factors)
      if (const auto t = truth(factor); t && !*t) return true;
  }
  // Rule (a factor that is exactly 0 at k): only where the forms above decline, the Select summand, or a
  // factor of the product summand, instantiated at k (Checker::instantiate_body: an instantiated Select whose condition
  // is decided visits only the arm it selects, through any chain of Selects, so the other source's reads need not exist)
  // is the constant 0. The summand is finite at every slot value (spec.facts.finite), so every factor is, and the product
  // is 0; the other factors are not instantiated (their reads may not exist at k), as above. This is the reference's own
  // value at k: a padded border member of a concatenation of zero rows and columns (torch.cat with zeros, then shifted
  // slices stacked into patches) is a chain of decided Selects ending at a zero arm. Exact. Work: at most one
  // instantiation per candidate (at most 16), the body matcher's own (cached per template and capture).
  for (Id candidate : candidates) {
    tick();
    if (checker.instantiate_body(candidate, cap) == arena.zero) { ++arena.stats["linear_reduction_zero_factor_members"]; return true; }
  }
  return false;
}

// The value with every Call node listed in `sums` replaced by its sum of members (instantiated_target):
// an exact rewrite, as expand_targets. Fold bodies are not entered (a Call there is under a binder).
// Memoized over the DAG; operators are rebuilt by the shared reapply.
inline auto LinearReductionPattern::expand_calls(Id root, const std::unordered_map<Id, Id> &sums) -> Id {
  std::unordered_map<Id, Id> memo;
  std::vector<std::pair<Id, bool>> todo{{root, false}};
  while (!todo.empty()) {
    tick(); auto [id, ready] = todo.back(); todo.pop_back();
    if (memo.contains(id)) continue;
    const auto &n = arena.nodes[id];
    if (n.op == "call" || n.op == "fold" || n.args.empty()) {
      const auto it = sums.find(id);
      memo.emplace(id, it == sums.end() ? id : it->second); continue;
    }
    if (!ready) {
      todo.emplace_back(id, true);
      for (Id child : n.args) if (!memo.contains(child)) todo.emplace_back(child, false);
      continue;
    }
    std::vector<Id> args; args.reserve(n.args.size());
    bool changed = false;
    for (Id child : n.args) { args.push_back(memo.at(child)); changed |= args.back() != child; }
    memo.emplace(id, changed ? checker.reapply(id, args) : id);
  }
  return memo.at(root);
}

// The value of `root` with the free variable `var` replaced by the constant `value`, for a value inside var's
// domain: every node that depends on var is rebuilt by the shared reapply (nested Folds included, except one
// that binds var itself). A rebuilt opaque node (a read at the instantiated coordinate, say) keeps the facts
// of the node it instantiates: those facts hold for every value of var in its domain, hence at this one.
// Exact. O(nodes that depend on var).
inline auto LinearReductionPattern::instance_at(Id root, Id var, Id value) -> Id {
  std::unordered_map<Id, Id> memo;
  std::vector<std::pair<Id, bool>> todo{{root, false}};
  while (!todo.empty()) {
    tick(); auto [id, ready] = todo.back(); todo.pop_back();
    if (memo.contains(id)) continue;
    if (id == var) { memo.emplace(id, value); continue; }
    if (!arena.depends(id, var)) { memo.emplace(id, id); continue; }
    const auto &n = arena.nodes[id];
    const bool shadow = n.op == "fold" && n.args.size() == 2 && n.data.size() == 2 && n.data[0] == Q(var);
    if (shadow) { memo.emplace(id, id); continue; }
    if (!ready) {
      todo.emplace_back(id, true);
      for (Id child : n.args) if (!memo.contains(child)) todo.emplace_back(child, false);
      continue;
    }
    std::vector<Id> args; args.reserve(n.args.size());
    for (Id child : n.args) args.push_back(memo.at(child));
    memo.emplace(id, checker.reapply(id, args));
  }
  return memo.at(root);
}

// Rule (explicit instances of a small Sum): a Sum Fold init + sum_{k < n} body(k) with n at most
// max_unmatched_members is that explicit sum, its binder replaced by each constant k (instance_at, the
// Arena's own constructors). Applied to the Folds outside other Folds whose body holds no Fold (the instances
// are then explicit terms, comparable with a reference reduction's members; a nested reduction would only be
// copied once per instance), at most max_unrolled_instances instances in all (else the value is returned
// unchanged). Exact: the Fold denotes that sum.
inline auto LinearReductionPattern::unroll_small_folds(Id root) -> Id {
  std::unordered_map<Id, Id> memo;
  size_t instances = 0;
  std::vector<std::pair<Id, bool>> todo{{root, false}};
  while (!todo.empty()) {
    tick(); auto [id, ready] = todo.back(); todo.pop_back();
    if (memo.contains(id)) continue;
    const auto &n = arena.nodes[id];
    if (n.op == "fold") {
      Id value = id;
      if (n.tag == "Sum" && n.args.size() == 2 && n.data.size() == 2 && n.data[0].denominator() == 1 &&
          n.data[1].denominator() == 1 && n.data[1] >= 0 &&
          (n.data[1] <= Q(sentryward::work_bounds::RouteBound(max_unmatched_members)) || (sentryward::work_bounds::Hit(), false))) {
        const Id var = n.data[0].numerator().convert_to<Id>();
        const size_t count = n.data[1].numerator().convert_to<size_t>();
        const Id init = n.args[0], body = n.args[1];
        bool nested = false;
        std::vector<Id> scan{body};
        std::unordered_set<Id> seen;
        while (!scan.empty() && !nested) {
          tick(); const Id x = scan.back(); scan.pop_back();
          if (!seen.insert(x).second) continue;
          const auto &m = arena.nodes[x];
          nested = m.op == "fold";
          if (m.op != "call") scan.insert(scan.end(), m.args.begin(), m.args.end());
        }
        if (nested) { memo.emplace(id, id); continue; }
        if (sentryward::work_bounds::Over(instances += count, max_unrolled_instances)) return root;
        std::vector<Id> terms{init};
        for (size_t k = 0; k < count && value != invalid; ++k) {
          tick();
          const Id instance = instance_at(body, var, arena.constant(Q(Z(k))));
          if (instance == invalid) value = invalid; else terms.push_back(instance);
        }
        value = value == invalid ? id : arena.add(std::move(terms));
      }
      memo.emplace(id, value); continue;
    }
    if (n.args.empty() || n.op == "call") { memo.emplace(id, id); continue; }
    if (!ready) {
      todo.emplace_back(id, true);
      for (Id child : n.args) if (!memo.contains(child)) todo.emplace_back(child, false);
      continue;
    }
    std::vector<Id> args; args.reserve(n.args.size());
    bool changed = false;
    for (Id child : n.args) { args.push_back(memo.at(child)); changed |= args.back() != child; }
    memo.emplace(id, changed ? checker.reapply(id, args) : id);
  }
  return memo.at(root);
}

// Rule (residue split), see the declaration. The value with every eligible Sum Fold (nested ones included,
// innermost first) replaced by the sum of its residue classes; the input value when none is eligible or the
// instance bound would be exceeded.
inline auto LinearReductionPattern::split_residue_folds(Id root) -> Id {
  std::unordered_map<Id, Id> memo;
  size_t instances = 0;
  bool split_any = false;
  // The least common multiple of the small constant moduli m of imod(e, m) nodes of `body` whose operand
  // depends on `var` (Folds that bind var themselves are not entered); 0 when there is none or it exceeds
  // max_residue_modulus.
  const auto residue_modulus = [&](Id body, Id var) -> size_t {
    size_t modulus = 1;
    std::vector<Id> scan{body};
    std::unordered_set<Id> seen;
    while (!scan.empty()) {
      scan_tick(); const Id x = scan.back(); scan.pop_back();
      if (!seen.insert(x).second || !arena.depends(x, var)) continue;
      const auto &m = arena.nodes[x];
      if (m.op == "fold" && m.data.size() == 2 && m.data[0] == Q(var)) continue;
      if (m.op == "imod" && m.args.size() == 1 && m.data.size() == 1 && m.data[0].denominator() == 1 &&
          m.data[0] >= 2 && m.data[0] <= Q(max_residue_modulus)) {
        modulus = std::lcm(modulus, m.data[0].numerator().convert_to<size_t>());
        if (modulus > max_residue_modulus) return 0;
      }
      if (m.op != "call") scan.insert(scan.end(), m.args.begin(), m.args.end());
    }
    return modulus > 1 ? modulus : 0;
  };
  std::vector<std::pair<Id, bool>> todo{{root, false}};
  while (!todo.empty()) {
    scan_tick(); auto [id, ready] = todo.back(); todo.pop_back();
    if (memo.contains(id)) continue;
    const auto &n = arena.nodes[id];
    if (n.args.empty() || n.op == "call") { memo.emplace(id, id); continue; }
    if (!ready) {
      todo.emplace_back(id, true);
      for (Id child : n.args) if (!memo.contains(child)) todo.emplace_back(child, false);
      continue;
    }
    std::vector<Id> args; args.reserve(n.args.size());
    bool changed = false;
    for (Id child : n.args) { args.push_back(memo.at(child)); changed |= args.back() != child; }
    Id value = changed ? checker.reapply(id, args) : id;
    const auto &f = arena.nodes[value];
    if (f.op == "fold" && f.tag == "Sum" && f.args.size() == 2 && f.data.size() == 2 && f.facts.finite &&
        f.data[0].denominator() == 1 && f.data[0] >= 0 && f.data[0] < Q(arena.nodes.size()) &&
        f.data[1].denominator() == 1 && f.data[1] >= 2) {
      const Id var = f.data[0].numerator().convert_to<Id>();
      const Z count = f.data[1].numerator();
      const Id init = f.args[0], body = f.args[1];
      const size_t modulus = residue_modulus(body, var);
      if (modulus && count >= Z(modulus) && !sentryward::work_bounds::Over(instances += modulus, max_residue_instances)) {
        std::vector<Id> terms{init};
        for (size_t r = 0; r < modulus; ++r) {
          scan_tick();
          const Z classes = (count - Z(r) + Z(modulus) - 1) / Z(modulus);
          const Id u = arena.var("residue-class:" + std::to_string(value) + ":" + std::to_string(modulus) + ":" +
                             std::to_string(r), Q(0), Q(classes - 1));
          const Id at = arena.add({arena.mul({arena.constant(Q(Z(modulus))), u}), arena.constant(Q(Z(r)))});
          const Id member = instance_at(body, var, at);
          // A class of one or two members is that explicit sum (instance_at at each u): no range is left to
          // keep, and its members' indices are constants, which the reference's index selections need.
          if (classes <= 2) {
            for (Z k = 0; k < classes; ++k) terms.push_back(instance_at(member, u, arena.constant(Q(k))));
            continue;
          }
          terms.push_back(arena.intern("fold", {arena.zero, member}, {Q(u), Q(classes)}, "Sum",
                                   arena.fold_facts(arena.zero, member, Q(classes), false, u)));
        }
        value = arena.add(std::move(terms));
        split_any = true;
        ++arena.stats["linear_reduction_residue_split_folds"];
      }
    }
    memo.emplace(id, value);
  }
  return split_any ? memo.at(root) : root;
}

// Rule (small reductions under nonlinear operators of the reference): the reference value with every
// eligible Call outside Fold bodies that is not a target of this attempt (one under a reciprocal, say:
// the normalizer of a weighted mean) replaced by its sum of members, where instantiated_target expands
// it (at most max_unmatched_members members, masked members decided 0 dropped). At most
// max_closure_targets such Calls. Exact (each Call denotes that sum). The input value when none expands.
inline auto LinearReductionPattern::expand_small_calls(Id root) -> Id {
  std::unordered_map<Id, Id> sums;
  std::vector<Id> todo{root};
  std::unordered_set<Id> seen{root};
  while (!todo.empty()) {
    tick(); const Id id = todo.back(); todo.pop_back();
    const auto &n = arena.nodes[id];
    if (n.op == "fold") continue;
    if (n.op == "call") {
      if (sentryward::work_bounds::AtLeast(sums.size(), max_closure_targets)) break;
      if (n.data.size() != 1 || n.data[0].denominator() != 1 || n.data[0] < 0 ||
          n.data[0] >= Q(checker.specs.size()) || !n.facts.finite) continue;
      const Id sid = n.data[0].numerator().convert_to<Id>();
      if (!checker.active_specs.contains(sid) || !checker.literal_binder_free(sid)) continue;
      const Target target{sid, n.args};
      if (std::any_of(targets.begin(), targets.end(), [&](const Target &t) { return target_call(id, t); })) continue;
      if (const Id sum = instantiated_target(target, true); sum != invalid) sums.emplace(id, sum);
      continue;
    }
    for (Id child : n.args) if (seen.insert(child).second) todo.push_back(child);
  }
  if (sums.empty()) return root;
  ++arena.stats["linear_reduction_small_call_expansions"];
  return expand_calls(root, sums);
}

inline auto LinearReductionPattern::complete_with_zero_gaps(std::vector<Box> boxes, const Target &target) -> bool {
  const Z &count = checker.specs[target.sid].count;
  std::vector<std::pair<Z,Z>> intervals;
  for (const auto &box : boxes) {
    tick(); if (box.mult != 1) return false;
    auto axes = box.axes;
    std::sort(axes.begin(), axes.end());
    Z size = 1;
    for (const auto &[stride, extent] : axes) {
      tick(); if (extent <= 0 || stride <= 0) return false;
      if (extent == 1) continue;
      if (stride != size) return false; // Not a dense interval; do not enumerate.
      size *= extent;
    }
    Z end = box.start + size;
    if (box.start < 0 || end > count) return false;
    intervals.emplace_back(box.start, std::move(end));
  }
  std::sort(intervals.begin(), intervals.end());
  Z cursor = 0;
  for (const auto &[begin,end] : intervals) {
    tick();
    if (begin < cursor) return false; // A repeated contribution is not a gap.
    if (begin > cursor) {
      if (!zero_on_interval(target,cursor,begin)) return false;
      boxes.push_back({cursor,1,{{1,begin-cursor}}});
    }
    cursor = end;
  }
  if (cursor < count) {
    if (!zero_on_interval(target,cursor,count)) return false;
    boxes.push_back({cursor,1,{{1,count-cursor}}});
  }
  // Keep the independent multiplicity/coverage certificate after adding only
  // proven-zero missing contributions. Present terms were matched in full.
  return cover_boxes(boxes,count,arena);
}

inline auto LinearReductionPattern::complete(const Key &key, const Group &group) -> bool {
  const Z &count = checker.specs[targets[key.target].sid].count;
  if (group.multiplicity > count) return false;
  if (group.multiplicity < count) {
    const auto &root = checker.patterns.nodes[checker.specs[targets[key.target].sid].pattern];
    bool masked = root.op == "select";
    if (root.op == "mul" && root.args.size() <= 16)
      for (Id child : root.args) masked |= checker.patterns.nodes[child].op == "select";
    // Unmasked incomplete groups retain their cheap cardinality rejection.
    if (!masked) return false;
  }
  auto cache_key = std::pair(group.piece, key.target);
  if (auto it = coverage_cache.find(cache_key); it != coverage_cache.end()) return it->second;
  struct Work { Id piece; bool leave; };
  std::vector<Work> todo{{group.piece, false}};
  std::vector<std::pair<Id, Z>> domains; std::vector<Box> boxes;
  bool valid = true;
  while (!todo.empty()) {
    tick(); auto w = todo.back(); todo.pop_back();
    const auto &p = checker.pieces[w.piece];
    if (w.leave) domains.pop_back();
    else if (p.kind == PieceNode::Concat) {
      todo.push_back({p.right, false}); todo.push_back({p.left, false});
    } else if (p.kind == PieceNode::Bind) {
      domains.emplace_back(p.var, p.count);
      todo.push_back({w.piece, true}); todo.push_back({p.left, false});
    } else {
      auto b = checker.box(p.index, domains);
      if (!b) { valid = false; break; }
      boxes.push_back(std::move(*b));
    }
  }
  if (!valid) {
    // Rule (coverage by output-coordinate cases): a leaf whose index is not a box over the binders also
    // depends on free coordinates; decided per value of those coordinates (complete_by_coordinate_cases).
    valid = complete_by_coordinate_cases(key, group);
    coverage_cache.emplace(cache_key, valid); return valid;
  }
  valid = covers(std::move(boxes), key, group);
  coverage_cache.emplace(cache_key, valid); return valid;
}

// Rule (explicitly written members of a reduction): a group whose leaves cover the target's
// domain [0, n) exactly once except a few indices E (at most max_explicit_gaps, and at most the reference root's written
// addends besides one Call: a candidate filter; every box of multiplicity one, every
// point inside the domain and met once) is c * sum_{k not in E} s(k) = c * (T - sum_{e in E} s(e)), with s(e) the
// target's own summand instantiated at e (Checker::instantiate_body, as instantiated_target; it never invents an opaque
// read). Returns sum_{e in E} s(e), or invalid. Used by prove_attempt only for a target that no other route completed
// (the reference spells a full reduction minus its last member, the kernel sums the rest). Exact: the identity of a
// finite sum split at E. Work: one walk of the piece forest and one presence bitmap of n bytes (n at most
// max_nested_count, route-scaled), points enumerated once each (at most n, else a repeat declines), at most
// max_explicit_gaps instantiations; its own counter, so the decomposition's node budget is not charged.
inline auto LinearReductionPattern::explicit_gap_members(const Key &key, const Group &group, size_t written) -> Id {
  const Target &target = targets[key.target];
  const Spec &spec = checker.specs[target.sid];
  const Z &count = spec.count;
  if (spec.maximum || !spec.facts.finite || count <= 0 || group.multiplicity <= 0 || group.multiplicity >= count ||
      target.parameters.size() + 1 != spec.slots) return invalid;
  // Candidate filter (not a work bound): the missing members must be few enough to be among the reference's own
  // written terms (`written`, the addends of the reference root besides one Call) and at most max_explicit_gaps.
  if (count - group.multiplicity > Z(std::min(written, max_explicit_gaps))) return invalid;
  if (count > Z(sentryward::work_bounds::RouteBound(max_nested_count))) { sentryward::work_bounds::Hit(); return invalid; }
  const size_t n = count.convert_to<size_t>();
  std::vector<char> present(n, 0);
  uint64_t work = 0;
  const uint64_t limit = uint64_t(n) + sentryward::work_bounds::RouteBound(coordinate_case_work);
  struct Work { Id piece; bool leave; };
  std::vector<Work> todo{{group.piece, false}};
  std::vector<std::pair<Id, Z>> domains;
  size_t points = 0;
  while (!todo.empty()) {
    arena.check();
    if (++work > limit) { sentryward::work_bounds::Hit(); return invalid; }
    auto w = todo.back(); todo.pop_back();
    const auto &p = checker.pieces[w.piece];
    if (w.leave) { domains.pop_back(); continue; }
    if (p.kind == PieceNode::Concat) { todo.push_back({p.right, false}); todo.push_back({p.left, false}); continue; }
    if (p.kind == PieceNode::Bind) {
      domains.emplace_back(p.var, p.count);
      todo.push_back({w.piece, true}); todo.push_back({p.left, false});
      continue;
    }
    const auto b = checker.box(p.index, domains);
    if (!b || b->mult != 1) return invalid;
    // The box's points start + sum_i stride_i j_i (0 <= j_i < extent_i), in mixed radix.
    Z size = 1;
    for (const auto &[stride, extent] : b->axes) { if (stride <= 0 || extent <= 0) return invalid; size *= extent; }
    if (size > Z(n)) return invalid;
    std::vector<Z> digit(b->axes.size(), 0);
    for (Z m = 0; m < size; ++m) {
      if (++work > limit) { sentryward::work_bounds::Hit(); return invalid; }
      Z at = b->start;
      for (size_t i = 0; i < digit.size(); ++i) at += b->axes[i].first * digit[i];
      if (at < 0 || at >= count) return invalid;
      char &seen = present[at.convert_to<size_t>()];
      if (seen) return invalid;  // a repeated contribution
      seen = 1; ++points;
      for (size_t i = 0; i < digit.size(); ++i) { if (++digit[i] < b->axes[i].second) break; digit[i] = 0; }
    }
  }
  if (Z(points) != group.multiplicity) return invalid;
  std::vector<Id> cap = capture(target, invalid), members;
  for (size_t e = 0; e < n; ++e) {
    if (present[e]) continue;
    cap[spec.axis] = arena.constant(Q(Z(e)));
    const Id member = checker.instantiate_body(spec.pattern, cap);
    if (member == invalid || !arena.nodes[member].facts.finite) return invalid;
    members.push_back(member);
  }
  if (members.empty()) return invalid;
  ++arena.stats["linear_reduction_explicit_gap_closures"];
  return arena.add(std::move(members));
}

// Rule (members met zero times or twice; only in the rewritten-reference routes, multiplicity_closures):
// a group of target T = Sum_{k<n} s(k) whose leaves meet each index k of [0, n) m_k times (boxes of the piece forest,
// each point counted with its box's multiplicity; every point inside the domain) is
//   c * Sum_k m_k s(k) = c * (T + Sum_k (m_k - 1) s(k)),
// an identity of finite sums. Members with m_k = 1 need nothing; an index whose instance s(k) is exactly 0 (a masked
// member: Checker::instantiate_body gives the constant 0) contributes nothing whatever m_k is. Returns
// Sum_{k : m_k != 1, s(k) != 0} (m_k - 1) s(k), or invalid when that needs more than max_multiplicity_corrections
// units (sum of |m_k - 1|), when an instance cannot be built, or when nothing is corrected. The closure is then
// c * T + c * correction and the final exact comparison of prove_attempt decides as for every closure (the kernel's
// own terms for those members are in its residual, or cancel there). Two such groups arise where a kernel adds a
// diagonal term (exp2(g_i - g_i) = 1 omitted) once under one target and the reference spells it inside another, or
// where two equal products from two reductions were both matched to one target. Work: one walk of the piece forest
// and a count per index (n at most max_nested_count, route-scaled), at most n instantiations.
inline auto LinearReductionPattern::multiplicity_correction(const Key &key, const Group &group) -> Id {
  const Target &target = targets[key.target];
  const Spec &spec = checker.specs[target.sid];
  const Z &count = spec.count;
  if (spec.maximum || !spec.facts.finite || count <= 0 || group.multiplicity <= 0 ||
      target.parameters.size() + 1 != spec.slots) return invalid;
  if (count > Z(sentryward::work_bounds::RouteBound(max_nested_count))) { sentryward::work_bounds::Hit(); return invalid; }
  const size_t n = count.convert_to<size_t>();
  std::vector<Z> met(n, 0);
  uint64_t work = 0;
  const uint64_t limit = uint64_t(n) + sentryward::work_bounds::RouteBound(coordinate_case_work);
  struct Work { Id piece; bool leave; };
  std::vector<Work> todo{{group.piece, false}};
  std::vector<std::pair<Id, Z>> domains;
  while (!todo.empty()) {
    arena.check();
    if (++work > limit) { sentryward::work_bounds::Hit(); return invalid; }
    auto w = todo.back(); todo.pop_back();
    const auto &p = checker.pieces[w.piece];
    if (w.leave) { domains.pop_back(); continue; }
    if (p.kind == PieceNode::Concat) { todo.push_back({p.right, false}); todo.push_back({p.left, false}); continue; }
    if (p.kind == PieceNode::Bind) {
      domains.emplace_back(p.var, p.count);
      todo.push_back({w.piece, true}); todo.push_back({p.left, false});
      continue;
    }
    const auto b = checker.box(p.index, domains);
    if (!b || b->mult <= 0) return invalid;
    Z size = 1;
    for (const auto &[stride, extent] : b->axes) { if (stride <= 0 || extent <= 0) return invalid; size *= extent; }
    if (size > Z(n)) return invalid;
    std::vector<Z> digit(b->axes.size(), 0);
    for (Z m = 0; m < size; ++m) {
      if (++work > limit) { sentryward::work_bounds::Hit(); return invalid; }
      Z at = b->start;
      for (size_t i = 0; i < digit.size(); ++i) at += b->axes[i].first * digit[i];
      if (at < 0 || at >= count) return invalid;
      met[at.convert_to<size_t>()] += b->mult;
      for (size_t i = 0; i < digit.size(); ++i) { if (++digit[i] < b->axes[i].second) break; digit[i] = 0; }
    }
  }
  std::vector<Id> cap = capture(target, invalid), terms;
  Z units = 0;
  for (size_t k = 0; k < n; ++k) {
    if (met[k] == 1) continue;
    if (++work > limit) { sentryward::work_bounds::Hit(); return invalid; }
    cap[spec.axis] = arena.constant(Q(Z(k)));
    const Id member = checker.instantiate_body(spec.pattern, cap);
    if (member == invalid || !arena.nodes[member].facts.finite) return invalid;
    if (member == arena.zero) continue;
    const Z excess = met[k] - 1;
    units += excess < 0 ? -excess : excess;
    if (units > Z(max_multiplicity_corrections)) return invalid;
    terms.push_back(arena.mul({arena.constant(Q(excess)), member}));
  }
  if (terms.empty()) return invalid;
  ++arena.stats["linear_reduction_multiplicity_closures"];
  return arena.add(std::move(terms));
}

// The coverage decision of complete() for the boxes of one group: exact multiplicity-one coverage of the
// target's domain, or (a masked target) the zero-gap and zero-edge completions.
inline auto LinearReductionPattern::covers(std::vector<Box> boxes, const Key &key, const Group &group) -> bool {
  const Z &count = checker.specs[targets[key.target].sid].count;
  return group.multiplicity == count ? cover_boxes(boxes, count, arena)
             : complete_with_zero_gaps(boxes, targets[key.target]) ||
                   complete_with_zero_edge(std::move(boxes), targets[key.target], group.multiplicity);
}

// Rule (coverage by output-coordinate cases). The group's terms were matched to the target's summand at
// their indices as identities in every free variable, so the group's value is c * sum_{leaves l} s(i_l), and
// it is c * target wherever the multiset of the leaves' reduction indices covers the target's domain as
// complete() requires. A leaf index may depend, besides the binders of its Bind pieces, on free coordinates
// U of the output (the kernel permutes the reduction order by an output coordinate: a bank-conflict
// rotation of the start column by one bit of the output row). When every u in U is a var with integer bounds
// and the bounded domains have at most max_case_values points in all, the coverage is decided at each point
// sigma of that product separately: every leaf index with U replaced by sigma (the Arena's own constructors,
// checker.reapply) must be a box over its binders, and those boxes must pass the same coverage decision
// (covers). Exact: every input gives U a value inside its bounds, and at that value the group's sum is the
// complete target; the bounds may only over-approximate the values U takes (more points are checked, never
// fewer). Work: at most max_case_values points times the index nodes that depend on U, bounded by
// coordinate_case_work (its own counter, so the decomposition's node budget is not charged); used only where
// some leaf index is not a box (the decline path of complete()).
inline auto LinearReductionPattern::complete_by_coordinate_cases(const Key &key, const Group &group) -> bool {
  struct Leaf { Id index; std::vector<std::pair<Id, Z>> domains; };
  std::vector<Leaf> leaves;
  struct Work { Id piece; bool leave; };
  std::vector<Work> todo{{group.piece, false}};
  std::vector<std::pair<Id, Z>> domains;
  uint64_t work = 0;
  const uint64_t limit = sentryward::work_bounds::RouteBound(coordinate_case_work);
  const auto step = [&] {
    arena.check();
    if (++work > limit) { sentryward::work_bounds::Hit(); return false; }
    return true;
  };
  while (!todo.empty()) {
    if (!step()) return false;
    auto w = todo.back(); todo.pop_back();
    const auto &p = checker.pieces[w.piece];
    if (w.leave) domains.pop_back();
    else if (p.kind == PieceNode::Concat) {
      todo.push_back({p.right, false}); todo.push_back({p.left, false});
    } else if (p.kind == PieceNode::Bind) {
      domains.emplace_back(p.var, p.count);
      todo.push_back({w.piece, true}); todo.push_back({p.left, false});
    } else leaves.push_back({p.index, domains});
  }
  // U: the free variables of the leaf indices that no enclosing Bind piece binds.
  std::vector<Id> coordinates;
  for (const auto &leaf : leaves)
    for (Id v : arena.nodes[leaf.index].free) {
      if (!step()) return false;
      if (std::any_of(leaf.domains.begin(), leaf.domains.end(), [&](const auto &d) { return d.first == v; })) continue;
      if (std::find(coordinates.begin(), coordinates.end(), v) == coordinates.end()) coordinates.push_back(v);
    }
  if (coordinates.empty()) return false;
  std::sort(coordinates.begin(), coordinates.end());
  std::vector<std::pair<Z, Z>> ranges;
  Z points = 1;
  for (Id v : coordinates) {
    const auto &n = arena.nodes[v];
    if (n.op != "var" || !n.bounds || n.bounds->first.denominator() != 1 || n.bounds->second.denominator() != 1 ||
        n.bounds->second < n.bounds->first) return false;
    const Z lo = n.bounds->first.numerator(), hi = n.bounds->second.numerator();
    points *= hi - lo + 1;
    if (points > Z(sentryward::work_bounds::RouteBound(max_case_values))) { sentryward::work_bounds::Hit(); return false; }
    ranges.emplace_back(lo, hi);
  }
  // The index with every coordinate of U at the point's value (memo per point).
  std::vector<Z> point;
  for (const auto &r : ranges) point.push_back(r.first);
  std::vector<Id> constants(coordinates.size(), invalid);
  std::unordered_map<Id, Id> memo;
  const std::function<Id(Id)> at = [&](Id x) -> Id {
    if (auto it = memo.find(x); it != memo.end()) return it->second;
    if (!step()) return invalid;
    const auto &n = arena.nodes[x];
    Id result = x;
    if (const auto it = std::lower_bound(coordinates.begin(), coordinates.end(), x);
        it != coordinates.end() && *it == x) result = constants[size_t(it - coordinates.begin())];
    else if (std::any_of(coordinates.begin(), coordinates.end(), [&](Id v) { return arena.depends(x, v); })) {
      if (n.op == "fold" || n.op == "call") return invalid;  // a coordinate under a binder: not an index form
      std::vector<Id> args; args.reserve(n.args.size());
      for (Id child : n.args) { const Id c = at(child); if (c == invalid) return invalid; args.push_back(c); }
      result = checker.reapply(x, args);
    }
    memo.emplace(x, result);
    return result;
  };
  for (;;) {
    memo.clear();
    for (size_t j = 0; j < point.size(); ++j) constants[j] = arena.constant(Q(point[j]));
    std::vector<Box> boxes;
    for (const auto &leaf : leaves) {
      const Id index = at(leaf.index);
      if (index == invalid) return false;
      auto b = checker.box(index, leaf.domains);
      if (!b) return false;
      boxes.push_back(std::move(*b));
    }
    if (!covers(std::move(boxes), key, group)) return false;
    size_t j = 0;
    for (; j < point.size(); ++j) {
      if (point[j] < ranges[j].second) { ++point[j]; break; }
      point[j] = ranges[j].first;
    }
    if (j == point.size()) break;
  }
  ++arena.stats["linear_reduction_coordinate_case_coverage_proofs"];
  return true;
}

// A masked target whose matched contributions (any box shapes, interleaved strides included) leave
// out exactly one interval at the end of the reduction domain, or at its start: the interval
// [covered, count) (or [0, count - covered)) is proved to be a zero of the complete reference
// summand (zero_on_interval: the mask is false there), and the boxes plus that interval cover the
// domain exactly once (cover_boxes: the exact generating-polynomial identity). Then the sum of the
// contributions is the complete reduction: the left-out terms are 0. Exact. Used only where the
// dense-interval gap rule above declines. O(boxes) plus at most two zero proofs.
inline auto LinearReductionPattern::complete_with_zero_edge(std::vector<Box> boxes, const Target &target, const Z &covered) -> bool {
  const Z &count = checker.specs[target.sid].count;
  if (covered <= 0 || covered >= count) return false;
  for (const bool suffix : {true, false}) {
    const Z lo = suffix ? covered : Z(0), hi = suffix ? count : count - covered;
    if (!zero_on_interval(target, lo, hi)) continue;
    boxes.push_back({lo, 1, {{1, hi - lo}}});
    if (cover_boxes(boxes, count, arena)) { ++arena.stats["linear_reduction_zero_edge_coverage_proofs"]; return true; }
    boxes.pop_back();
  }
  return false;
}

inline auto LinearReductionPattern::add_polynomial(Polynomial &to, const Polynomial &from, Q scale) -> void {
  if (scale == 0) return;
  for (const auto &[key, c] : from) {
    scalar_tick(); to[key] += scale * c;
    if (to[key] == 0) to.erase(key);
    if (to.size() > budget.polynomial_terms) { sentryward::work_bounds::Hit(); throw Miss{"polynomial_terms"}; }
  }
}

inline auto LinearReductionPattern::multiply(const Polynomial &x, const Polynomial &y) -> Polynomial {
  Polynomial result;
  for (const auto &[kx, cx] : x) for (const auto &[ky, cy] : y) {
    scalar_tick();
    if (kx.size() + ky.size() > budget.polynomial_degree) { sentryward::work_bounds::Hit(); throw Miss{"polynomial_degree"}; }
    Monomial key; key.reserve(kx.size() + ky.size());
    std::merge(kx.begin(), kx.end(), ky.begin(), ky.end(), std::back_inserter(key));
    result[key] += cx * cy;
    if (result[key] == 0) result.erase(key);
    if (result.size() > budget.polynomial_terms) { sentryward::work_bounds::Hit(); throw Miss{"polynomial_terms"}; }
  }
  return result;
}

inline auto LinearReductionPattern::materialize(Id root) -> Id {
  if (root == invalid) return arena.zero;
  std::vector<std::pair<Id, bool>> todo{{root, false}};
  while (!todo.empty()) {
    tick(); auto [id, ready] = todo.back(); todo.pop_back();
    if (materialized.contains(id)) continue;
    const Witness &w = witnesses[id];
    if (!ready) {
      todo.emplace_back(id, true);
      if (w.left != invalid && !materialized.contains(w.left)) todo.emplace_back(w.left, false);
      if (w.right != invalid && !materialized.contains(w.right)) todo.emplace_back(w.right, false);
      continue;
    }
    Id value;
    if (w.kind == Witness::Original) value = w.value;
    else if (w.kind == Witness::Add) {
      // add_raw preserves the witness forest; ordinary a.add would repeatedly
      // flatten growing partial prefixes before it is known whether they close.
      Id l = materialized.at(w.left), r = materialized.at(w.right);
      const auto &lf = arena.nodes[l].facts, &rf = arena.nodes[r].facts;
      value = arena.intern("add_raw", {l, r}, {Q(1), Q(1)}, "",
                       {lf.finite && rf.finite, false, false});
    } else if (w.kind == Witness::Scale) {
      Id inner = materialized.at(w.left);
      value = arena.intern("mul", {w.value, inner}, {Q(1)}, "",
                       {arena.nodes[w.value].facts.finite && arena.nodes[inner].facts.finite, false, false});
    }
    else {
      Id body = materialized.at(w.left);
      value = arena.intern("fold", {arena.zero, body}, {Q(w.variable), Q(w.count)}, "Sum",
                       {arena.nodes[body].facts.finite, false, false});
    }
    materialized.emplace(id, value);
  }
  return materialized.at(root);
}

} // namespace rg
