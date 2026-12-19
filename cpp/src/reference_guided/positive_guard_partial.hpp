#pragma once
#include "checker.hpp"
#include "exponential_polynomial.hpp"
#include "linear_reduction_pattern.hpp"

namespace rg {

// Rule (equal reciprocal-square-root guards). A family whose two values are not
// total because each takes rsqrt(g) of a finite g that is not proved positive (a one-pass variance
// E[x^2] invD - mean^2 + eps with a rounded invD = f32(1/D) > 1/D is negative for some reals) is compared as two
// partial functions:
//  1. Same domain. The guards of each side are collected on its raw import and on its normalized value
//     (ExponentialPolynomial::domain with positive_guards): every non-finite node on the path from the output must be
//     a sum or product (defined where its operands are) or rsqrt(g) with g finite (defined exactly where g > 0); any
//     other partial node (a reciprocal, a Fold, an unknown operator) declines. Each guard argument is brought to its
//     normal form (Checker::normalize); the four sets (reference raw / normalized, kernel raw / normalized) must be
//     the same set of expressions. Then the reference is defined exactly where the kernel is: both are defined
//     exactly where every g of the common set is positive. Different conditions decline (no proof attempted).
//  2. Equal values on that domain. In both normalized values every rsqrt(g) is replaced by one atom per guard
//     expression, the node reciprocalsqrt(g) tagged "on_positive_argument" with the facts finite and positive
//     (true on the domain, where g > 0); its parents are rebuilt by their constructors (Checker::reapply). The two
//     substituted values, normalized again (the reference first, which sets the family's reduction vocabulary), are
//     compared by the exact normal form, else by a complete linear reduction proof. A proof treats the atom as an
//     arbitrary value (or uses only its facts), so it holds in particular at rsqrt(g) wherever g > 0.
// The family is then equal as a partial function (same domain, equal values there): equivalence_contract
// "same_domain_and_equal_values"; total definedness stays not proven (the raw values are not finite), and the
// result reports it (total_definedness_not_proven), as for the reciprocal domains of the partial-function
// route. Without such guards the route declines at once (no_positive_guard), so other families are unaffected.
// Cost: four bounded domain walks (ExponentialPolynomialBudget work), one normalization per guard, a substitution
// over the non-finite nodes only (finite subtrees are kept as they are), and one normalization plus at most one
// exact equality and one linear-reduction proof of the substituted pair; only for families every route above left
// unproved.
struct PositiveGuardPartial {
  Checker &checker;
  std::string last_failure;
  explicit PositiveGuardPartial(Checker &c) : checker(c) {}

  std::optional<J> prove(Id reference_value, Id kernel_value, Id reference_normal, Id kernel_normal) {
    Arena &a = checker.arena;
    ExponentialPolynomial guards(a, checker.ep_budget());
    auto raw_left = guards.domain(reference_value, true), raw_right = guards.domain(kernel_value, true);
    auto norm_left = guards.domain(reference_normal, true), norm_right = guards.domain(kernel_normal, true);
    if (norm_left.positive.empty() && norm_right.positive.empty() && raw_left.positive.empty() &&
        raw_right.positive.empty())
      return decline("no_positive_guard");
    if (!raw_left.supported || !raw_right.supported || !norm_left.supported || !norm_right.supported)
      return decline("unsupported_partial_operator");
    if (!raw_left.nonzero.empty() || !raw_right.nonzero.empty() || !norm_left.nonzero.empty() ||
        !norm_right.nonzero.empty())
      return decline("reciprocal_guard_present");
    std::map<Id, Id> canonical_of;  // representative -> normal form
    auto canonical = [&](const std::set<Id> &conditions) {
      std::set<Id> result;
      for (Id condition : conditions) {
        auto [it, fresh] = canonical_of.try_emplace(condition, invalid);
        if (fresh) it->second = checker.normalize(condition);
        result.insert(it->second);
      }
      return result;
    };
    const auto gl = canonical(raw_left.positive), gr = canonical(raw_right.positive);
    const auto nl = canonical(norm_left.positive), nr = canonical(norm_right.positive);
    if (gl != gr || gl != nl || gr != nr) return decline("guards_differ");
    for (Id g : gl)
      if (!a.nodes[g].facts.finite) return decline("guard_not_finite");
    // One atom per guard expression.
    std::unordered_map<Id, Id> atoms;
    for (const auto *nodes : {&norm_left.positive_nodes, &norm_right.positive_nodes})
      for (Id node : *nodes) {
        const Id g = canonical_of.at(guards.alpha.representative(a.nodes[node].args[0]));
        atoms.emplace(node, a.intern("reciprocalsqrt", {g}, {}, "on_positive_argument", Facts{true, true, true}));
      }
    const Id e = substitute(reference_normal, atoms), o = substitute(kernel_normal, atoms);
    if (e == invalid || o == invalid) return decline("substitution_declined");
    if (!a.nodes[e].facts.finite || !a.nodes[o].facts.finite) return decline("substituted_values_not_finite");
    J proof{{"method", "equal_positive_guards_then_values_on_the_domain"},
            {"guards", gl.size()}, {"guard_conditions", "every guard expression > 0 (rsqrt argument)"},
            {"extra_input_assumptions", false}};
    try {
      const Id expected = checker.normalize(e, true), kernel = checker.normalize(o);
      if (!a.nodes[expected].facts.finite || !a.nodes[kernel].facts.finite)
        return decline("normalized_values_not_finite");
      if (checker.scalar.equal(expected, kernel)) {
        proof["then"] = "exact_normal_form";
        ++a.stats["positive_guard_partial_proofs"];
        return proof;
      }
      LinearReductionPattern linear(checker);
      if (auto reduction = linear.prove(expected, kernel)) {
        proof["then"] = reduction->receipt;
        ++a.stats["positive_guard_partial_proofs"];
        return proof;
      }
      return decline("values_not_proved: " + linear.last_failure);
    } catch (const Unsupported &) {
      return decline("unsupported_normalization");
    }
  }

private:
  std::optional<J> decline(std::string reason) {
    last_failure = std::move(reason);
    ++checker.arena.stats["positive_guard_partial_declines"];
    return std::nullopt;
  }
  // root with every rsqrt node of `atoms` replaced by its atom; only non-finite nodes are entered (a finite node
  // contains no guard: domain() never enters one either), sums and products rebuilt by their constructors.
  // invalid for any other non-finite node. O(non-finite nodes + their operand lists).
  Id substitute(Id root, const std::unordered_map<Id, Id> &atoms) {
    Arena &a = checker.arena;
    using Step = Checker::RebuildStep;
    return checker.rebuild_bottom_up(root, [&] { a.check(); return true; }, [&](Id id) {
      if (auto it = atoms.find(id); it != atoms.end()) return Step::to(it->second);
      const auto &n = a.nodes[id];
      if (n.facts.finite) return Step::to(id);
      if (n.op != "add" && n.op != "add_raw" && n.op != "mul") return Step{Step::abort};
      return Step{};
    });
  }
};

}  // namespace rg
