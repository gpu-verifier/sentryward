#pragma once
#include "linear_reduction_pattern.hpp"
#include "sentryward/algorithm/base/table_reset.h"

namespace rg {

// ---- Rule (complete instance sets of a reference Call; the last route of prove()) ----------------------------
// A reference Call T = Sum_{s<N} b(s) (a Sum spec of count N, b its summand at T's own arguments) and a flat sum
// of the optimized value whose terms hold every instance v_s = b(s) (as Checker::instantiate_body builds it, an
// existing or newly interned node) once, with coefficients k_s:
//   Sum_s k_s v_s + R = c T + Sum_{s : k_s != c} (k_s - c) v_s + R      for any constant c.
// It is the definition of T (T = Sum_s v_s) and the distributivity of a finite real sum, so it holds for every
// value of the free variables; R is the sum's other terms. c is the coefficient most instances carry; the route
// rewrites a sum only where at most max_instance_remainders instances carry another one. A kernel's flat form of
// x_k - mean (the mean of all x_j folded into one sum: coefficient 1 - 1/N at j = k, -1/N elsewhere) becomes
// x_k - (1/N) T, and a sum of the squares (x_k - (1/N) T)^2 over all k becomes the variance Call. The shared-sum
// closure (close_shared_sums, inner_target_rewrite) declines this form, as there no group of one coefficient
// covers all of T's members.
//
// Targets: the reference's Calls outside Fold bodies (any position, under nonlinear operators too) and the Calls
// nested in their summands whose arguments do not depend on the summation coordinate (nested_target, as
// inner_target_rewrite), at most max_instance_targets; Sum specs only (no maximum), finite, binder-free, count at
// most max_instance_count (route-scaled). Every instance must be instantiable, and a single term of its own
// (Arena::terms: one product, possibly scaled), pairwise distinct; a constant-zero instance contributes nothing
// and needs no term; any other constant instance makes the target unusable here.
// An instance that does not instantiate (one of its reads is not in the Arena) is a zero instance when masked_out
// proves it exactly 0 at that index (a padded member of a concatenation of zero rows, whose operand
// reads the kernel never makes, as instantiated_target does). So the route's probes and instance sets do not depend
// on reads that other families of the same comparison segment built: a family compared alone in a later round's
// fresh segment completes the same sets.
// The optimized value is rebuilt bottom-up outside Folds and Calls (their bodies are kept), every sum with the
// rewrite applied after its operands were rebuilt (so a sum of rewritten squares can complete the next target).
// The rewritten value is then compared with the reference by the exact scalar engine and, where that declines,
// by the ordinary route (direct). Exact: only identities above are applied; nothing is sampled.
// Cost: per target the instantiations up to its first nonzero instance (the probe, among the first
// max_instance_probes); the N instantiations and the hash map of N entries only for a target whose probe term some
// sum holds (then once per attempt). The rebuild visits each
// node of the optimized value outside Folds once and each operand of a sum at most twice per target (probe scan, one
// hash lookup), bounded by max_instance_work (route-scaled, a route bound).
// Rule (masked instance, see above): `masked` is LinearReductionPattern::masked_out at s. The zero-factor counter of
// prove_attempt's padded-member gate is restored afterwards, so this route's own use does not open that gate
// elsewhere. Exact: masked_out proves the instance 0.
template <class Masked> inline bool instance_set_masked(Arena &a, Masked &&masked) {
  static const std::string zero_factor_key{"linear_reduction_zero_factor_members"};
  const auto before = a.stats.find(zero_factor_key);
  const std::optional<uint64_t> kept = before == a.stats.end() ? std::nullopt : std::optional<uint64_t>(before->second);
  const bool result = masked();
  if (!result) return false;  // masked_out counts only a member its zero-factor form proves 0
  if (kept) a.stats[zero_factor_key] = *kept;
  else if (const auto added = a.stats.find(zero_factor_key); added != a.stats.end()) a.stats.erase(added);
  ++a.stats["linear_reduction_instance_set_masked_members"];
  return true;
}

inline auto LinearReductionPattern::instance_set_targets(Id reference, size_t arity) -> std::vector<InstanceSet> {
  std::vector<InstanceSet> sets;
  std::vector<Target> found;
  const auto usable = [&](Id sid, size_t arguments) {
    const Spec &spec = checker.specs[sid];
    return !spec.maximum && spec.facts.finite && spec.count > 0 && arguments + 1 == spec.slots &&
           checker.literal_binder_free(sid);
  };
  const auto add_target = [&](const Target &t) {
    if (std::any_of(found.begin(), found.end(), [&](const Target &x) { return x.sid == t.sid && x.parameters == t.parameters; }))
      return;
    if (found.size() >= max_instance_targets) return;
    found.push_back(t);
  };
  // Reference Calls outside Fold bodies, in first-visit order.
  std::vector<Id> todo{reference};
  std::unordered_set<Id> seen;
  while (!todo.empty()) {
    instance_tick(); const Id id = todo.back(); todo.pop_back();
    if (!seen.insert(id).second) continue;
    const auto &n = arena.nodes[id];
    if (n.op == "fold") continue;
    if (n.op == "call") {
      if (n.data.size() != 1 || n.data[0].denominator() != 1 || n.data[0] < 0 || n.data[0] >= Q(checker.specs.size())) continue;
      const Id sid = n.data[0].numerator().convert_to<Id>();
      if (usable(sid, n.args.size()) && n.facts.finite) add_target({sid, std::vector<Id>(n.args.begin(), n.args.end())});
      continue;
    }
    for (auto it = n.args.rbegin(); it != n.args.rend(); ++it) todo.push_back(*it);
  }
  // Calls nested in those targets' summands at arguments free of the summation coordinate.
  for (size_t t = 0; t < found.size(); ++t) {
    const Spec &spec = checker.specs[found[t].sid];
    const std::vector<Id> cap = capture(found[t], invalid);
    std::vector<Id> pattern_todo{spec.pattern};
    std::unordered_set<Id> pattern_seen;
    while (!pattern_todo.empty()) {
      instance_tick(); const Id p = pattern_todo.back(); pattern_todo.pop_back();
      if (!pattern_seen.insert(p).second) continue;
      const auto &pn = checker.patterns.nodes[p];
      if (pn.op != "call") { pattern_todo.insert(pattern_todo.end(), pn.args.begin(), pn.args.end()); continue; }
      const auto nested = nested_target(p, cap);
      if (!nested || !usable(nested->sid, nested->parameters.size())) continue;
      add_target(*nested);
    }
  }
  // Each target's probe: its first nonzero instance (a few instantiations). The full set is built only when a sum
  // of the optimized value holds the probe's term (instance_set_build), so a target no sum can complete costs these
  // instantiations and one membership test per scanned sum.
  for (const Target &t : found) {
    const Spec &spec = checker.specs[t.sid];
    if (spec.count > Z(sentryward::work_bounds::RouteBound(max_instance_count))) { sentryward::work_bounds::Hit(); continue; }
    InstanceSet set{t, {}, {}, 0, spec.count.convert_to<size_t>()};
    for (size_t s = 0; s < set.count && set.probe == invalid; ++s) {
      // Rule scope: the probe is one of the first max_instance_probes instances (a target whose first members are
      // all masked to 0 is not taken), so a target no sum can hold costs at most that many instantiations.
      if (s >= max_instance_probes || s > arity) break;
      instance_tick();
      Id v = checker.instantiate_body(spec.pattern, capture(t, arena.constant(Q(s))));
      if (v == invalid && instance_set_masked(arena, [&] { return masked_out(t, Z(s)); })) v = arena.zero;
      if (v == invalid || !arena.nodes[v].facts.finite) break;
      if (v == arena.zero) continue;
      const auto terms = arena.terms(v);
      if (terms.size() == 1 && terms[0].second != 0 && arena.nodes[terms[0].first].op != "const" && terms[0].first != arena.one)
        set.probe = terms[0].first;
      break;
    }
    if (set.probe != invalid) sets.push_back(std::move(set));
  }
  return sets;
}

// The complete instance set of a target (on first use): every instance, the index of the nonzero ones' terms. Marks
// the set failed when an instance cannot be built, is not a single term, is a constant, or repeats a term.
inline auto LinearReductionPattern::instance_set_build(InstanceSet &set, size_t arity) -> bool {
  if (set.built) return !set.failed;
  set.built = true;
  const Spec &spec = checker.specs[set.target.sid];
  set.instances.reserve(std::min(set.count, arity + 1));
  for (size_t s = 0; s < set.count; ++s) {
    if (s - set.zeros > arity) { set.failed = true; return false; }  // more nonzero instances than any sum holds
    instance_tick();
    Id v = checker.instantiate_body(spec.pattern, capture(set.target, arena.constant(Q(s))));
    if (v == invalid && instance_set_masked(arena, [&] { return masked_out(set.target, Z(s)); })) v = arena.zero;
    if (v == invalid || !arena.nodes[v].facts.finite) { set.failed = true; return false; }
    set.instances.push_back(v);
    if (v == arena.zero) { ++set.zeros; continue; }
    const auto terms = arena.terms(v);
    if (terms.size() != 1 || terms[0].second == 0 || arena.nodes[terms[0].first].op == "const" || terms[0].first == arena.one ||
        !set.index.emplace(terms[0].first, std::pair<size_t, Q>(s, terms[0].second)).second) { set.failed = true; return false; }
  }
  return true;
}

// The rewrite of one flat sum against one instance set; invalid when it does not apply.
inline auto LinearReductionPattern::instance_set_sum(Id sum, InstanceSet &set, size_t arity) -> Id {
  const auto &n = arena.nodes[sum];
  if (n.op != "add" || n.args.size() != n.data.size() || !n.facts.finite || set.failed) return invalid;
  if (!set.built) {
    // Probe first: a sum without the first nonzero instance's term cannot hold the complete set.
    bool held = false;
    for (Id x : n.args) { instance_tick(); if (x == set.probe) { held = true; break; } }
    if (!held || !instance_set_build(set, arity)) return invalid;
  }
  if (n.args.size() + set.zeros < set.count) return invalid;  // cheap: too few terms to hold every instance
  // Coefficient of each instance (k_s = coefficient of its term / the instance's own scale).
  std::vector<std::pair<size_t, Q>> members;
  std::vector<size_t> others;
  members.reserve(set.count);
  for (size_t j = 0; j < n.args.size(); ++j) {
    instance_tick();
    const auto it = set.index.find(n.args[j]);
    if (it == set.index.end()) { others.push_back(j); continue; }
    members.emplace_back(it->second.first, n.data[j] / it->second.second);
  }
  if (members.size() + set.zeros != set.count) return invalid;  // terms are distinct nodes: one per instance
  // c: the coefficient most instances carry (ties: the smaller value, a deterministic choice).
  std::map<Q, size_t> votes;
  for (const auto &[s, k] : members) ++votes[k];
  auto best = votes.begin();
  for (auto it = votes.begin(); it != votes.end(); ++it) if (it->second > best->second) best = it;
  const Q c = best->first;
  if (members.size() - best->second > max_instance_remainders) return invalid;
  std::vector<Id> terms;
  terms.reserve(others.size() + members.size() - best->second + 1);
  for (size_t j : others) terms.push_back(arena.mul({arena.constant(n.data[j]), n.args[j]}));
  terms.push_back(arena.mul({arena.constant(c), checker.call(set.target.sid, set.target.parameters)}));
  for (const auto &[s, k] : members)
    if (k != c) terms.push_back(arena.mul({arena.constant(k - c), set.instances[s]}));
  const Id value = arena.add(std::move(terms));
  if (!arena.nodes[value].facts.finite) return invalid;
  return value;
}

inline auto LinearReductionPattern::instance_set_rewrite(Id root, std::vector<InstanceSet> &sets, size_t arity) -> Id {
  std::unordered_map<Id, Id> memo;
  std::vector<std::pair<Id, bool>> todo{{root, false}};
  while (!todo.empty()) {
    instance_tick();
    auto [id, ready] = todo.back(); todo.pop_back();
    if (memo.contains(id)) continue;
    const auto &n = arena.nodes[id];
    if (n.args.empty() || n.op == "fold" || n.op == "call") { memo.emplace(id, id); continue; }
    if (!ready) {
      todo.emplace_back(id, true);
      for (Id child : n.args) if (!memo.contains(child)) todo.emplace_back(child, false);
      continue;
    }
    std::vector<Id> args;
    args.reserve(n.args.size());
    bool changed = false;
    for (Id child : n.args) { args.push_back(memo.at(child)); changed |= args.back() != child; }
    Id value = changed ? checker.reapply(id, args) : id;
    for (InstanceSet &set : sets)
      if (const Id rewritten = instance_set_sum(value, set, arity); rewritten != invalid) {
        value = rewritten;
        ++arena.stats["linear_reduction_instance_set_sums"];
      }
    memo.emplace(id, value);
  }
  return memo.at(root);
}

inline auto LinearReductionPattern::instance_set_attempt(Id reference, Id kernel) -> std::optional<LinearReductionProof> {
  if (!checker.exponential_mode) return {};
  Id rewritten = invalid;
  instance_work = 0;
  try {
    // Cheap gates first. (1) A scan of the reference only: without a reference Call outside Fold bodies there is no
    // target and the kernel value is not scanned at all.
    {
      bool any_call = false;
      std::vector<Id> todo{reference};
      sentryward::algorithm::VisitedIds seen;
      while (!todo.empty() && !any_call) {
        instance_tick(); const Id id = todo.back(); todo.pop_back();
        if (!seen.insert(id)) continue;
        const auto &n = arena.nodes[id];
        if (n.op == "fold") continue;
        if (n.op == "call") { any_call = true; break; }
        todo.insert(todo.end(), n.args.begin(), n.args.end());
      }
      if (!any_call) return {};
    }
    // (2) The targets and their probes (reference-side work and at most max_instance_probes instantiations each).
    std::vector<InstanceSet> sets = instance_set_targets(reference, max_instance_count);
    if (sets.empty()) return {};
    // (3) One walk of the kernel value outside Folds and Calls (a stamped visited set, no allocation per node): the
    // largest arity of a finite flat sum, and whether any such sum holds a probe's term. Nothing is rebuilt unless one
    // does.
    size_t arity = 0;
    bool held = false;
    {
      std::vector<Id> todo{kernel};
      sentryward::algorithm::VisitedIds seen;
      while (!todo.empty()) {
        instance_tick(); const Id id = todo.back(); todo.pop_back();
        if (!seen.insert(id)) continue;
        const auto &n = arena.nodes[id];
        if (n.op == "fold" || n.op == "call") continue;
        if (n.op == "add" && n.facts.finite) {
          arity = std::max(arity, n.args.size());
          if (!held)
            for (Id x : n.args) {
              for (const InstanceSet &set : sets) if (x == set.probe) { held = true; break; }
              if (held) break;
            }
        }
        todo.insert(todo.end(), n.args.begin(), n.args.end());
      }
    }
    if (!held) return {};
    rewritten = instance_set_rewrite(kernel, sets, arity);
  } catch (const Miss &) { return {}; } catch (const Unsupported &) { return {}; }
  if (rewritten == kernel) return {};
  ++arena.stats["linear_reduction_instance_set_attempts"];
  if (checker.scalar.equal(reference, rewritten)) {
    ++arena.stats["linear_reduction_instance_set_proofs"];
    return LinearReductionProof{reference, {
        {"method", "complete_instance_sets_then_exact_equality"},
        {"route", "instance_sets"},
        {"equality", "exact EP equality of the reference and the rewritten optimized value"}}};
  }
  LinearReductionAttemptMemos memos(checker);
  auto result = direct(reference, rewritten);
  if (!result) return {};
  memos.keep = true;
  ++arena.stats["linear_reduction_instance_set_proofs"];
  result->receipt["route"] = "instance_sets";
  return result;
}

} // namespace rg
