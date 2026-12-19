#pragma once
#include "linear_reduction_pattern.hpp"

namespace rg {

// The Checker's exponent closure (Checker::exponent_closure, installed by the comparison). One
// closure query (value, spec, parameters) runs close_target in its own pattern on one standard
// linear-reduction budget. Every closure that query reaches in turn (a query from its own term
// match: Checker::closure_owner, set by OwnerScope in match, is then a closure pattern) runs on what
// the enclosing query has left and is charged to it, the contract of every nested sub-proof, so all
// work of a query, nested queries included, is bounded by that one budget. A nested query cut off by
// the enclosing budget unwinds with the enclosing query's Miss and is not stored. Every query's
// result is stored (Checker::exponent_closure_cache: the identity, or invalid when the decomposition
// did not close within its budget) and a recurring query costs nothing, so the total closure work is
// at most one budget per distinct query, however many matches reach it. Exact: only close_target's
// own result is returned.
inline auto LinearReductionPattern::owned_closure(Checker &checker, Id value, Id sid, const std::vector<Id> &parameters) -> std::optional<Id> {
  auto key = std::tuple(value, sid, parameters);
  if (auto it = checker.exponent_closure_cache.find(key); it != checker.exponent_closure_cache.end()) {
    ++checker.arena.stats["masked_exponent_closure_reuses"];
    if (it->second == invalid) return std::nullopt;
    // The Call's construction registers its active definition (Checker::call): kept on reuse.
    checker.call(sid, parameters);
    return it->second;
  }
  LinearReductionPattern *owner = checker.closure_owner;
  const bool nested = owner && owner->closure_query;
  LinearReductionPattern closure(checker, nested ? owner->remaining_budget() : scaled_budget(checker.budget_scale, checker.reduction_targets));
  closure.mark_closure_query();
  const auto closed = closure.close_target(value, sid, parameters);
  if (nested) owner->charge(closure);
  else checker.arena.stats["masked_exponent_closure_nodes"] += closure.visits;  // nested queries' work included
  ++checker.arena.stats[nested ? "masked_exponent_closure_nested_queries" : "masked_exponent_closure_queries"];
  checker.exponent_closure_cache.emplace(std::move(key), closed ? *closed : invalid);
  return closed;
}

// The value as R + C * call(sid, parameters) when its decomposition with that single target
// (the ordinary exact route: weighted terms, coordinate-dependent input scales kept with each
// term, mandatory body proofs, case-split merges) has exactly one group, it is complete
// (exact multiplicity-one coverage), and its coefficient C is finite; R is the materialized
// residual. nullopt otherwise. Used by the Checker's masked matcher to close a reduction inside
// a merged exponent (owned_closure). This pattern's budgets apply.
inline auto LinearReductionPattern::close_target(Id value, Id sid, const std::vector<Id> &parameters) -> std::optional<Id> {
  scan_visits = 0; visits = piece_count = scalar_work = choices = 0; distributed_terms = 0;
  targets = {Target{sid, parameters}}; witnesses.clear(); original_witnesses.clear(); coverage_cache.clear();
  scalar_cache.clear(); witness_cache.clear(); materialized.clear(); completed_targets.clear();
  try {
    Form form = decompose(value);
    merge_case_equal_groups(form);
    if (form.groups.size() != 1) return {};
    const auto &[key, group] = *form.groups.begin();
    if (!arena.nodes[key.coefficient].facts.finite || !complete(key, group)) return {};
    ++arena.stats["linear_reduction_target_closures"];
    // The witness forest's raw sums (materialize keeps them unflattened) are rebuilt as ordinary
    // sums where finite, so the caller reads the residual's terms. Same value.
    std::unordered_map<Id, Id> flat;
    const std::function<Id(Id)> ordinary = [&](Id x) -> Id {
      if (auto it = flat.find(x); it != flat.end()) return it->second;
      tick();
      const auto &n = arena.nodes[x];
      Id result = x;
      if (n.facts.finite && n.op == "add_raw" && n.args.size() == n.data.size()) {
        const auto args = n.args; const auto data = n.data;
        std::vector<Id> terms;
        for (size_t j = 0; j < args.size(); ++j) terms.push_back(arena.mul({arena.constant(data[j]), ordinary(args[j])}));
        result = arena.add(std::move(terms));
      }
      flat.emplace(x, result);
      return result;
    };
    return arena.add({ordinary(materialize(form.residual)), arena.mul({key.coefficient, checker.call(sid, parameters)})});
  } catch (const Miss &) { return {}; } catch (const Unsupported &) { return {}; }
}

// The Arena's count of members masked_out proved exactly 0 by its zero-factor form (looked up without inserting,
// so an absent counter stays absent from the counters report).
inline auto LinearReductionPattern::zero_factor_members() const -> uint64_t {
  static const std::string zero_factor_key{"linear_reduction_zero_factor_members"};
  const auto it = arena.stats.find(zero_factor_key);
  return it == arena.stats.end() ? 0 : it->second;
}

// Gate of the nested unroll (see prove_attempt): a padded member met in this segment, or among the target's own
// members (masked_out at each index until its zero-factor form proves one member 0).
inline auto LinearReductionPattern::padded_target(const Target &target) -> bool {
  if (padded_members_seen()) return true;
  const Spec &spec = checker.specs[target.sid];
  for (Z k = 0; k < spec.count; ++k) {
    tick();
    masked_out(target, k);
    if (padded_members_seen()) return true;
  }
  return false;
}

// Rule scope of the nested unroll (see prove_attempt): a Sum Fold body, or a product of input reads and constants.
inline auto LinearReductionPattern::dot_leaf(Id body) const -> bool {
  const auto &b = arena.nodes[body];
  if (b.op == "fold") return b.tag == "Sum";
  if (b.op != "mul" || b.args.empty()) return false;
  return std::all_of(b.args.begin(), b.args.end(), [&](Id x) { const auto &m = arena.nodes[x]; return m.op == "read" || m.op == "const"; });
}

// Rule (explicit instances of nested small Sums, see prove_attempt): root with every Sum Fold of at most
// max_unmatched_members (route-scaled) instances over a dot_leaf body, outside Calls, replaced by init + its explicit
// instances, nested Folds included; root unchanged when more than max_unrolled_instances instances would be built.
inline auto LinearReductionPattern::unroll_nested_folds(Id root) -> Id {
  size_t instances = 0;
  bool over = false;
  using Step = Checker::RebuildStep;
  std::function<Id(Id)> run = [&](Id start) -> Id {
    const Id rebuilt = checker.rebuild_bottom_up(start, [&] { if (over) return false; tick(); return true; }, [&](Id id) {
      const auto &n = arena.nodes[id];
      if (n.op == "fold") {
        Id value = id;
        if (n.tag == "Sum" && n.args.size() == 2 && n.data.size() == 2 && n.data[0].denominator() == 1 &&
            n.data[1].denominator() == 1 && n.data[1] >= 0 && dot_leaf(n.args[1]) &&
            (n.data[1] <= Q(sentryward::work_bounds::RouteBound(max_unmatched_members)) || (sentryward::work_bounds::Hit(), false))) {
          const Id var = n.data[0].numerator().convert_to<Id>();
          const size_t count = n.data[1].numerator().convert_to<size_t>();
          const Id init = n.args[0], body = n.args[1];
          if (sentryward::work_bounds::Over(instances += count, max_unrolled_instances)) { over = true; return Step{Step::abort}; }
          std::vector<Id> terms{init};
          for (size_t k = 0; k < count && value != invalid; ++k) {
            tick();
            const Id instance = instance_at(body, var, arena.constant(Q(Z(k))));
            if (instance == invalid) value = invalid; else terms.push_back(instance);
          }
          value = value == invalid ? id : run(arena.add(std::move(terms)));
        }
        return Step::to(value);
      }
      if (n.args.empty() || n.op == "call") return Step::to(id);
      return Step{};
    });
    return over ? start : rebuilt;
  };
  const Id result = run(root);
  return over ? root : result;
}

// Whether root holds, outside Calls and Fold bodies, a Sum Fold whose body is a Sum Fold (the nested unroll's gate,
// see prove_attempt); memoized in `memo` for one attempt.
inline auto LinearReductionPattern::nested_dot_shape(Id root, std::optional<bool> &memo) -> bool {
  if (memo) return *memo;
  bool found = false;
  std::vector<Id> todo{root};
  std::unordered_set<Id> seen{root};
  while (!todo.empty() && !found) {
    tick(); const Id id = todo.back(); todo.pop_back();
    const auto &n = arena.nodes[id];
    if (n.op == "call") continue;
    if (n.op == "fold") {
      found = n.tag == "Sum" && n.args.size() == 2 && arena.nodes[n.args[1]].op == "fold" && arena.nodes[n.args[1]].tag == "Sum";
      continue;
    }
    for (Id child : n.args) if (seen.insert(child).second) todo.push_back(child);
  }
  memo = found;
  return found;
}

// Rule (small reductions under nonlinear operators of the reference, see prove_attempt): `expanded` with its small
// non-target Calls expanded against kernel_value (its small Sum Folds as explicit instances where targets were
// instantiated), by the exact EP equality or the exact case analysis; then, after a padded member, with the nested
// small Sum Folds explicit too, by the exact EP equality alone.
inline auto LinearReductionPattern::small_calls_close(Id expanded, Id kernel_value, bool instantiated) -> bool {
  const Id more = expand_small_calls(expanded);
  Id unrolled = kernel_value;
  if (instantiated) try { unrolled = unroll_small_folds(kernel_value); } catch (const Unsupported &) {}
  const bool closed = (more != expanded || unrolled != kernel_value) &&
                      (checker.scalar.equal(more, unrolled) || case_equal(more, unrolled, arena.one));
  if (!closed) {
    if (!instantiated || !padded_members_seen()) return false;
    Id deep = unrolled;
    try { deep = unroll_nested_folds(unrolled); } catch (const Unsupported &) {}
    if (deep == unrolled || !checker.scalar.equal(more, deep)) return false;
    ++arena.stats["linear_reduction_nested_unrolled_proofs"];
  }
  ++arena.stats["linear_reduction_small_call_proofs"];
  return true;
}

// Whether `expanded` equals `substituted` (kernel_value with reduction atoms substituted, see prove_attempt): by the
// exact EP equality (when the substitution changed it), the exact case analysis, or the chain case analysis.
inline auto LinearReductionPattern::atoms_close(Id expanded, Id kernel_value, Id substituted) -> bool {
  return (substituted != kernel_value && checker.scalar.equal(expanded, substituted)) ||
         case_equal(expanded, substituted, arena.one) || chain_case_equal(expanded, substituted);
}

inline auto LinearReductionPattern::prove_attempt(Id reference, Id kernel,
                                                 bool reuse_existing) -> std::optional<LinearReductionProof> {
  scan_visits = 0; visits = piece_count = scalar_work = choices = 0; distributed_terms = 0; factored_sums = 0; instantiated_receipt = J::array(); attempt_nested_closures = attempt_nested_gaps = 0; attempt_matched_terms = false;
  closed_groups = partial_groups = 0; local_form_merges = 0;
  bool extended_targets = false;  // see instantiate below
  targets.clear(); witnesses.clear(); original_witnesses.clear(); coverage_cache.clear();
  scalar_cache.clear(); witness_cache.clear(); materialized.clear(); completed_targets.clear(); last_failure.clear();
  shared_targets_skipped = false;
  try {
    if (!collect_targets(reference, kernel, reuse_existing)) return {};
    ++arena.stats["linear_reduction_pattern_attempts"];
    const Polynomial expected = checker.exponential_mode ? Polynomial{} : polynomial(reference);
    Form form = decompose(kernel);
    merge_case_equal_groups(form);
    attempt_matched_terms = !form.groups.empty();
    // Every successful certificate must close at least one group for every
    // reference target. Check this existing necessary condition before
    // expanding residual polynomials, which can be large even on a miss.
    std::set<Key> complete_groups;
    for (const auto &[key, group] : form.groups) {
      if (complete(key, group) || (nested_mode && complete_with_nested_gaps(key, group))) {
        complete_groups.insert(key);
        completed_targets.insert(key.target);
      }
    }
    std::map<size_t, Id> members;
    // A target no term matched is instantiated below (instantiated_target, `unmatched`); an input read of a
    // member is an existing node (instantiate_body never invents an opaque read). Where that instantiation
    // declines and the kernel reads those elements inside a small Sum Fold, the Fold's explicit instances
    // (unroll_small_folds, the same value) are built once and the instantiation is tried again, so that the
    // members' reads exist. Only the node store changes; no value is replaced.
    const auto unmatched = [&](size_t t) {
      return std::none_of(form.groups.begin(), form.groups.end(), [&](const auto &entry) { return entry.first.target == t; });
    };
    bool unrolled_members = false;
    // Two extensions of this instantiation, both only where the base form above declines:
    // - members that masked_out drops by its zero-factor form (a factor exactly 0 at that index) are counted;
    // - Rule (explicit instances of nested small Sums, unroll_nested_folds): where the instantiation still declines
    //   after the base unroll, the kernel's nested small Sum Folds (a Fold whose body holds Folds, which the base
    //   unroll leaves as they are) are built as their explicit instances once, and the instantiation is tried again,
    //   so that the members' reads exist (only the node store changes; no value is replaced here).
    // A target instantiated only with their help sets extended_targets: a decline of this attempt then reports
    // incomplete_targets (the reason it had without them), so the residue split retry of attempt() sees the base
    // decline, and the final comparison may also compare the kernel value with its nested small Sums explicit.
    // The value with every Sum Fold of at most max_unmatched_members (route-scaled) instances outside Calls replaced
    // by init + its explicit instances (instance_at, the Arena's own constructors), nested Folds included: an outer
    // Fold's instances hold copies of its inner Folds at a constant outer index, which are then expanded in turn. At
    // most max_unrolled_instances instances in all (route-scaled; else the value is returned unchanged and the bound is
    // recorded as hit). Exact: a Sum Fold denotes that finite sum. Work: at most that many instance_at rebuilds.
    // Gate of the nested unroll (both uses): it runs only in a comparison segment that has met a padded member, i.e. a
    // member that masked_out's zero-factor form proved exactly 0 (a reference that reads zero rows or columns
    // concatenated around its input, as a padded convolution does), in an instantiation of this segment (the counter lives in the
    // segment's Arena) or, for the instantiation itself, among the target's own members (padded_target: masked_out at
    // each index until its zero-factor form proves one member 0; at most the target's count, which the instantiation
    // step bounds by max_unmatched_members, route-scaled). Elsewhere (attention kernels, whose masks the base forms
    // decide) these steps do not run and the attempt is the base one. Only restricts where the extension runs: exact,
    // monotone.
    bool nested_unrolled = false;
    // Rule scope of the nested unroll: a Sum Fold whose body is another Sum Fold, or a product of input reads (and
    // constants): the dot-product leaves of an implicit-GEMM convolution, fold[Sum](fold[Sum](x * w)). Other Folds (an
    // attention kernel's exp-weighted terms, say) are left as they are, as the base unroll leaves nested Folds. A rule
    // scope, not a work bound: nothing is recorded as hit for a Fold outside it.
    // Gate of the nested unroll's instantiation use: the nested unroll creates a node the base unroll
    // (unroll_small_folds, run on the same value just before) did not only at a Sum Fold whose body is a Sum Fold (the
    // nested shape, outside other Folds' bodies and Calls, within the bound both use), or where the base unroll returned
    // the value unchanged (nothing to unroll, or its instance budget was exceeded and it stopped). Every other Fold it
    // expands is a Fold with no Fold in its body, which the base unroll expands into the same instances (instance_at,
    // hash-consed nodes). In that use only the node store matters (the value is discarded) and the instantiation is then
    // tried again, so where neither holds the nested unroll and the retry would change nothing and are skipped. Exact.
    // Cost: one walk of the kernel value outside Fold bodies (memoized per attempt).
    bool base_unroll_changed = false;
    std::optional<bool> nested_shape;
    const auto instantiate = [&](size_t t) {
      const uint64_t dropped = zero_factor_members();
      const bool alone = unmatched(t);
      Id sum = instantiated_target(targets[t], alone);
      if (sum == invalid && alone && !unrolled_members &&
          (checker.specs[targets[t].sid].count <= Z(sentryward::work_bounds::RouteBound(max_unmatched_members)) ||
           (sentryward::work_bounds::Hit(), false))) {
        unrolled_members = true;
        try { base_unroll_changed = unroll_small_folds(kernel) != kernel; } catch (const Unsupported &) {}
        sum = instantiated_target(targets[t], alone);
      }
      bool nested = false;
      if (sum == invalid && alone && unrolled_members && !nested_unrolled &&
          checker.specs[targets[t].sid].count <= Z(sentryward::work_bounds::RouteBound(max_unmatched_members)) &&
          padded_target(targets[t]) && (!base_unroll_changed || nested_dot_shape(kernel, nested_shape))) {
        nested_unrolled = true;
        try { unroll_nested_folds(kernel); } catch (const Unsupported &) {}
        sum = instantiated_target(targets[t], alone);
        nested = sum != invalid;
        if (nested) ++arena.stats["linear_reduction_nested_unrolled_targets"];
      }
      if (sum != invalid && (nested || zero_factor_members() != dropped)) extended_targets = true;
      return sum;
    };
    if (checker.exponential_mode)
      for (size_t t = 0; t < targets.size(); ++t)
        if (!completed_targets.contains(t))
          if (Id sum = instantiate(t); sum != invalid) {
            members.emplace(t, sum);
            completed_targets.insert(t);
            instantiated_receipt.push_back({{"spec", targets[t].sid},
                                            {"count", checker.specs[targets[t].sid].count.str()}});
          }
    // Rule (explicitly written members, explicit_gap_members): a target still incomplete after every route above
    // closes with a group that covers all but a few of its members, as c * (T - those members). Exact.
    std::map<Key, Id> gap_members;
    const auto &root = arena.nodes[reference];
    const size_t written = (root.op == "add" || root.op == "add_raw") && root.args.size() >= 2 ? root.args.size() - 1 : 0;
    if (completed_targets.size() != targets.size() && written > 0)
      for (const auto &[key, group] : form.groups) {
        if (completed_targets.contains(key.target) || complete_groups.contains(key)) continue;
        if (const Id gap = explicit_gap_members(key, group, written); gap != invalid) {
          gap_members.emplace(key, gap);
          complete_groups.insert(key);
          completed_targets.insert(key.target);
        }
      }
    // A target whose Call occurs in an instantiated member of such a closure (the written member's own inner Call,
    // e.g. K[63] * C3(63)) is accounted for by that member: the closed value carries it, and the final exact
    // comparison below matches it against the reference's written term. The gate is a necessary condition
    // (a target with no closing group cannot be proved); it decides no equality.
    if (!gap_members.empty() && completed_targets.size() != targets.size()) {
      std::vector<Id> todo;
      std::unordered_set<Id> seen;
      for (const auto &[key, gap] : gap_members) todo.push_back(gap);
      while (!todo.empty() && seen.size() <= 4096) {
        tick(); const Id id = todo.back(); todo.pop_back();
        if (!seen.insert(id).second) continue;
        const auto &n = arena.nodes[id];
        if (n.op == "call") {
          for (size_t t = 0; t < targets.size(); ++t)
            if (!completed_targets.contains(t) && target_call(id, targets[t])) {
              completed_targets.insert(t); ++arena.stats["linear_reduction_explicit_member_targets"];
            }
          continue;
        }
        if (n.op == "fold") continue;
        todo.insert(todo.end(), n.args.begin(), n.args.end());
      }
    }
    // Rule (members met zero times or twice, multiplicity_correction): in the rewritten-reference routes only
    // (multiplicity_closures), a target still incomplete after every rule above closes with a group whose members
    // differ from multiplicity one at a few nonzero members, as c * (T + correction). Exact.
    std::map<Key, Id> corrected_members;
    if (multiplicity_closures && completed_targets.size() != targets.size())
      for (const auto &[key, group] : form.groups) {
        if (completed_targets.contains(key.target) || complete_groups.contains(key)) continue;
        if (const Id correction = multiplicity_correction(key, group); correction != invalid) {
          corrected_members.emplace(key, correction);
          complete_groups.insert(key);
          completed_targets.insert(key.target);
        }
      }
    if (completed_targets.size() != targets.size()) throw Miss{"incomplete_targets"};
    const Id expanded = members.empty() ? reference : expand_targets(reference, members);
    Polynomial actual;
    std::vector<Id> ep_terms;
    if(checker.exponential_mode)ep_terms.push_back(materialize(form.residual));
    else actual=witness_polynomial(form.residual);
    J closures = J::array();
    for (const auto &[key, group] : form.groups) {
      if (complete_groups.contains(key)) {
        const auto &target = targets[key.target];
        Id value = arena.mul({key.coefficient, checker.call(target.sid, target.parameters)});
        if (const auto gap = gap_members.find(key); gap != gap_members.end())
          value = arena.add({value, arena.mul({arena.constant(Q(-1)), key.coefficient, gap->second})});
        if (const auto corrected = corrected_members.find(key); corrected != corrected_members.end())
          value = arena.add({value, arena.mul({key.coefficient, corrected->second})});
        if(checker.exponential_mode)ep_terms.push_back(value);
        else add_polynomial(actual, polynomial(value));
        ++closed_groups;
        closures.push_back({{"spec", target.sid}, {"count", checker.specs[target.sid].count.str()},
                            {"coefficient", arena.render(key.coefficient, 4)}});
        if (gap_members.contains(key)) closures.back()["explicit_members"] = true;
        if (corrected_members.contains(key)) closures.back()["corrected_multiplicities"] = true;
      } else {
        ++partial_groups;
        if(checker.exponential_mode)ep_terms.push_back(materialize(group.witness));
        else add_polynomial(actual, witness_polynomial(group.witness));
      }
    }
    if(checker.exponential_mode) {
      ++arena.stats["ep_reduction_outer_obligations"];
      // Rule (one spelling per running maximum, Checker::flat_maxima): when groups of this attempt merged
      // by equal local forms (two spellings of one running maximum in their coefficients), the kernel value
      // is taken with each maximum replaced by its flat local form (equal values), so its reduction atoms
      // and coefficients spell each running maximum once. Exact.
      const Id kernel_value = local_form_merges ? checker.flat_maxima(arena.add(ep_terms)) : arena.add(ep_terms);
      if (local_form_merges) ++arena.stats["linear_reduction_flat_maxima_outputs"];
      // Rule (small reductions under nonlinear operators of the reference, expand_small_calls): only after
      // every route below declined, the reference once more with its small non-target Calls expanded,
      // by the exact EP equality or the exact case analysis. Exact (an identity of the reference value).
      // Where small targets were expanded into their members (instantiated_target), the kernel value's own
      // small Sum Folds are compared as their explicit instances too (unroll_small_folds; same value).
      // Rule (explicit instances of nested small Sums): where targets were instantiated and the
      // comparison above declined, once more by the exact EP equality alone with the kernel value's nested small Sum
      // Folds as their explicit instances too (unroll_nested_folds on that value; same value).
      // Rule (the comparison of an extended attempt): where a target of this attempt was instantiated
      // only with the help of the extensions above (extended_targets), the attempt is decided by the exact EP equality
      // alone: of the expanded reference (its small non-target Calls expanded too, expand_small_calls) with the kernel
      // value, then with the kernel value whose small Sum Folds, nested ones included, are their explicit instances
      // (unroll_nested_folds; same value). Otherwise it declines with the reason it had without the extensions
      // (incomplete_targets); the case analyses of the base comparison below are not run for it. Exact: an EP equality
      // of two values that equal the reference and the kernel value. Cost: two EP equalities and one bounded unroll.
      if (extended_targets) {
        const Id more = expand_small_calls(expanded);
        bool closed = checker.scalar.equal(expanded, kernel_value) || (more != expanded && checker.scalar.equal(more, kernel_value));
        if (!closed) {
          Id deep = kernel_value;
          try { deep = unroll_nested_folds(kernel_value); } catch (const Unsupported &) {}
          closed = deep != kernel_value && checker.scalar.equal(more, deep);
          if (closed) ++arena.stats["linear_reduction_nested_unrolled_proofs"];
        }
        if (!closed) throw Miss{"incomplete_targets"};
      } else
      if(!checker.scalar.equal(expanded,kernel_value)) {
        // Reduction atoms of the kernel value, then the exact case analysis of both values;
        // where that declines and a factored Sum is a further atom candidate, once more with it.
        const Id substituted = substitute_reduction_atoms(expanded, kernel_value);
        if (!atoms_close(expanded, kernel_value, substituted)) {
          const Id wider = atom_products ? substitute_reduction_atoms(expanded, kernel_value, true) : substituted;
          if ((wider == substituted || !atoms_close(expanded, kernel_value, wider)) && !light_attempt(expanded, kernel_value)) {
            // Rule (one spelling per running maximum, as above, where no groups merged): a closed group's
            // coefficient carries a running maximum as the matched term's exponent spells it, and the rest of
            // the kernel value (a normalizer's sink term, say) may spell the same maximum with its operands
            // grouped otherwise. Once more with every maximum of the kernel value in its flat local form
            // (Checker::flat_maxima; equal values). Exact; only after every route above declined.
            const Id flat = local_form_merges ? kernel_value : checker.flat_maxima(kernel_value);
            if (flat == kernel_value) { if (!small_calls_close(expanded, kernel_value, !members.empty())) throw Miss{"ep_output_scalar"}; }
            else {
              ++arena.stats["linear_reduction_flat_maxima_retries"];
              const Id flat_substituted = substitute_reduction_atoms(expanded, flat);
              if (!atoms_close(expanded, kernel_value, flat_substituted) && !light_attempt(expanded, flat) && !small_calls_close(expanded, kernel_value, !members.empty())) throw Miss{"ep_output_scalar"};
              ++arena.stats["linear_reduction_flat_maxima_retry_proofs"];
            }
          }
        }
        ++arena.stats["linear_reduction_case_split_outputs"];
      }
    } else if (expected != actual) {
      // Coverage and residual accounting stay unchanged. Use the shared
      // scalar engine for the final algebraic comparison in EP mode.
      auto expression = [&](const Polynomial &poly) {
        std::vector<Id> terms;
        for (const auto &[key, coefficient] : poly) {
          scalar_tick();
          std::vector<Id> factors(key); factors.push_back(arena.constant(coefficient));
          terms.push_back(arena.mul(std::move(factors)));
        }
        return arena.add(std::move(terms));
      };
      if (!checker.exponential_mode ||
          !checker.scalar.equal(expression(expected), expression(actual)))
        throw Miss{"output_polynomial"};
    }
    ++arena.stats["linear_reduction_pattern_proofs"];
    if (extended_targets) ++arena.stats["linear_reduction_extended_target_proofs"];
    arena.stats["linear_reduction_closed_groups"] += closed_groups;
    arena.stats["linear_reduction_preserved_partial_groups"] += partial_groups;
    J receipt{
      {"method", "linear_reduction_combination_certificate"}, {"closures", closures},
      {"coverage", "exact_multiplicity_one_per_closed_group"},
      {"preserved_partial_groups", partial_groups}, {"visited_nodes", visits},
      {"contribution_pieces", piece_count}, {"witness_nodes", witnesses.size()},
      {"weighted_add_edges", distributed_terms},
      {"factor_choices", choices}, {"polynomial_work", scalar_work},
      {"output_polynomial_terms", actual.size()}};
    if (factor_weights) receipt["factored_weighted_sums"] = factored_sums;
    if (!instantiated_receipt.empty()) receipt["instantiated_targets"] = instantiated_receipt;
    if (nested_mode) {
      receipt["route"] = "nested";
      receipt["nested_closures"] = attempt_nested_closures;
      receipt["nested_gap_completions"] = attempt_nested_gaps;
    }
    return LinearReductionProof{reference, std::move(receipt)};
  } catch (const Miss &miss) {
    if (extended_targets) ++arena.stats["linear_reduction_extended_target_declines"];
    last_failure = extended_targets ? "incomplete_targets" : miss.reason;
    ++arena.stats["linear_reduction_decline_" + last_failure]; return {};
  } catch (const Unsupported &) {
    // An optional recognizer exhausting the existing local matcher's budget
    // must not turn an already imported comparison into a translation blocker.
    if (extended_targets) ++arena.stats["linear_reduction_extended_target_declines"];
    last_failure = extended_targets ? "incomplete_targets" : "unsupported_local_match";
    ++arena.stats["linear_reduction_decline_" + last_failure]; return {};
  }
}

// Term-wise distribution keeps a weight that belongs to the reference body
// matchable. Only when it exhausts its budget is the same attempt repeated
// with binder-independent weights factored out; that adds at most one more
// bounded attempt and leaves every distribution-budget-free proof unchanged.
inline auto LinearReductionPattern::attempt(Id reference, Id kernel, bool reuse_existing) -> std::optional<LinearReductionProof> {
  const auto once = [&](Id value) {
    factor_weights = false;
    auto result = prove_attempt(reference, value, reuse_existing);
    if (result || last_failure != "distribution_budget") return result;
    ++arena.stats["linear_reduction_factored_weight_retries"];
    FlagScope factored(factor_weights, true);
    return prove_attempt(reference, value, reuse_existing);
  };
  auto result = once(kernel);
  // Rule (residue split, split_residue_folds): where some target stayed incomplete although some terms matched,
  // the same attempt once more on the value whose Sum Folds are split into the residue classes of their binder
  // (the same value).
  if (result || last_failure != "incomplete_targets" || !attempt_matched_terms) return result;
  Id split = kernel;
  residue_split_tried = true;
  try { visits = 0; scan_visits = 0; split = split_residue_folds(kernel); } catch (const Miss &) { return result; }
  if (split == kernel) return result;
  ++arena.stats["linear_reduction_residue_split_retries"];
  return once(split);
}

inline auto LinearReductionPattern::direct(Id reference, Id kernel) -> std::optional<LinearReductionProof> {
  auto result = attempt(reference, kernel, true);
  if (result || !shared_targets_skipped) return result;
  // A shared call can coexist with still-expanded contributions to that
  // same sum (for example a second LayerNorm coefficient). Keep the
  // full-target proof as one bounded fallback; never discard the residual.
  ++arena.stats["linear_reduction_shared_target_fallbacks"];
  return attempt(reference, kernel, false);
}

// select(p, A, B) = select(p, A', B') for every p when A = A' and B = B' as
// total functions. Selects are descended only while both sides test the
// same predicate node. Every remaining arm pair is proved by the scalar
// engine or by a direct reduction proof (never by a further descent), so
// the work is the pairs' sub-proofs, each with this pattern's budgets.
inline auto LinearReductionPattern::select_arms(Id reference, Id kernel) -> std::optional<LinearReductionProof> {
  auto same_predicate = [&](Id l, Id r) {
    const auto &x = arena.nodes[l], &y = arena.nodes[r];
    return x.op == "select" && y.op == "select" && x.args.size() == 3 &&
           y.args.size() == 3 && x.args[0] == y.args[0];
  };
  if (!same_predicate(reference, kernel)) return {};
  size_t selects = 0, scalar_pairs = 0;
  J reductions = J::array();
  std::vector<std::pair<Id, Id>> todo{{reference, kernel}};
  while (!todo.empty()) {
    arena.check();
    auto [l, r] = todo.back(); todo.pop_back();
    if (same_predicate(l, r)) {
      ++selects;
      todo.emplace_back(arena.nodes[l].args[2], arena.nodes[r].args[2]);
      todo.emplace_back(arena.nodes[l].args[1], arena.nodes[r].args[1]);
      continue;
    }
    if (selects + scalar_pairs + reductions.size() > sentryward::work_bounds::RouteBound(max_select_arm_pairs)) {
      sentryward::work_bounds::Hit();
      last_failure = "select_arm_budget";
      ++arena.stats["linear_reduction_decline_" + last_failure]; return {};
    }
    if (checker.scalar.equal(l, r)) { ++scalar_pairs; continue; }
    LinearReductionPattern arm(checker, budget);
    auto proof = arm.direct(l, r);
    if (!proof) {
      last_failure = "select_arm" + (arm.last_failure.empty() ? "" : ":" + arm.last_failure);
      ++arena.stats["linear_reduction_select_arm_declines"]; return {};
    }
    reductions.push_back(std::move(proof->receipt));
  }
  ++arena.stats["linear_reduction_select_arm_proofs"];
  return LinearReductionProof{reference, {
      {"method", "select_arm_congruence"}, {"coverage", "same_predicate_nodes_equal_arms"},
      {"selects", selects}, {"scalar_arm_pairs", scalar_pairs},
      {"reduction_arm_pairs", reductions.size()}, {"first_reduction_arm", reductions.empty() ? J() : reductions[0]}}};
}

// Whether the reference's root sum or product holds two Calls of one spec at different arguments (cheap scan
// of the root's operands only).
inline auto LinearReductionPattern::repeated_spec_targets(Id reference) -> bool {
  const auto &r = arena.nodes[reference];
  if (r.op != "add" && r.op != "add_raw") return false;
  std::map<Id, Id> first;
  for (Id x : r.args) {
    const auto &n = arena.nodes[x];
    if (n.op != "call" || n.data.size() != 1 || n.data[0].denominator() != 1 || n.data[0] < 0) continue;
    const Id sid = n.data[0].numerator().convert_to<Id>();
    if (auto [it, inserted] = first.emplace(sid, x); !inserted && it->second != x) return true;
  }
  return false;
}

// Whether a root-level reference call has a nested-call body (cheap scan
// through add/mul shells; the nested route runs only then).
inline auto LinearReductionPattern::nested_targets(Id reference) -> bool {
  std::vector<Id> todo{reference};
  std::unordered_set<Id> seen{reference};
  size_t work = 0;
  while (!todo.empty()) {
    arena.check(); Id id = todo.back(); todo.pop_back();
    if (++work > budget.nodes) { sentryward::work_bounds::Hit(); return false; }
    const auto &n = arena.nodes[id];
    if (n.op == "call" && n.data.size() == 1 && n.data[0].denominator() == 1 && n.data[0] >= 0 &&
        n.data[0] < Q(checker.specs.size()) &&
        nested_body(checker.specs[n.data[0].numerator().convert_to<Id>()])) return true;
    if (n.op == "add" || n.op == "add_raw" || n.op == "mul")
      for (Id child : n.args) if (seen.insert(child).second) todo.push_back(child);
  }
  return false;
}

} // namespace rg
