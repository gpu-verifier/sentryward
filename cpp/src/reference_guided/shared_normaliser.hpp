#pragma once
#include "linear_reduction_pattern.hpp"
#include "unary_reduction_composition.hpp"

namespace rg {

// Rule (shared per-row terms of a normaliser). An output family whose kernel value is a
// product
//   ... * X(v) * u(A),   A = e + Sum_t c_t * P_t,   u in {rsqrt, sqrt},
// where v is a free output coordinate with the integer domain [lo, hi], X(v) is a factor of the product that
// depends on v, and every non-constant term P_t of the normaliser argument A holds X(k) = X restricted to v = k
// (Checker::restrict_axis) for some integer k in [lo, hi] as a squared factor (twice among its factors); the reference is a product with a reduction
// Call factor C(v) over the same coordinate v (an RMS normalisation: out[v] = o[v] * rsqrt(mean_k o[k]^2 + eps),
// written by the kernel with the values o[k] expanded). The rule proves X(v) = kappa * C(v) once, for the
// symbolic v (the exact normal form or a complete linear-reduction proof; kappa is the common coefficient of X's
// terms, or 1), and then replaces X by kappa * C and every X(k) by kappa * C(k) in the kernel value. The rewritten
// value is compared with the reference by the comparison's own proofs (exact normal form, unary congruence on the
// normaliser, linear reduction); the rule proves nothing by itself.
// Exact: X(v) = kappa C(v) holds for every v in [lo, hi] (v's bounds are part of the proof's context), so it holds
// at each integer k of that domain, and restrict_axis is a capture-safe substitution: X(k) = kappa C(k) for each
// replaced occurrence; replacing equal values by equal values is congruence. Nothing is replaced unless the proof
// succeeds, and each replaced node is matched by node identity (a hash-consed restriction of X).
// Cost: one proof per candidate (X, C, kappa) pair, at most max_candidates; hi - lo + 1 <= max_points restrictions of
// X, each O(nodes of X that depend on v); one bottom-up rebuild of the kernel value outside Folds and Calls.
// The per-row sums are then shared atoms instead of a polynomial expanded through the square.
class SharedNormaliser {
  Checker &checker;
  Arena &arena;

public:
  static constexpr size_t max_points = 1024, max_candidates = 4;
  std::string last_failure;
  J receipt = J::object();
  bool attempted = false;  // a row proof was attempted (reference values other than the family's were normalized)
  explicit SharedNormaliser(Checker &owner) : checker(owner), arena(owner.arena) {}

  // An RMS or L2 normaliser: rsqrt or sqrt of a sum (softmax denominators, recip of a sum, are the online-softmax
  // route's).
  static bool unary(const Node &n) {
    return (n.op == "reciprocalsqrt" || n.op == "sqrt") && n.args.size() == 1;
  }

  // The kernel value with the per-row terms replaced, or nullopt (last_failure says why).
  std::optional<Id> rewrite(Id reference, Id kernel) {
    last_failure.clear(); receipt = J::object();
    const Node top = arena.nodes[kernel], ref = arena.nodes[reference];  // copies: the Arena grows below
    if (top.op != "mul" || ref.op != "mul") return fail("not_a_product");
    // Normaliser arguments: unary factors whose argument is a sum of at least two terms.
    std::vector<Id> boundaries;
    for (Id f : top.args) {
      const auto &n = arena.nodes[f];
      if (unary(n) && arena.nodes[n.args[0]].op == "add" && arena.nodes[n.args[0]].args.size() >= 2) boundaries.push_back(f);
    }
    if (boundaries.empty()) return fail("no_normaliser");
    size_t candidates = 0;
    for (Id x : top.args) {
      const Node xn = arena.nodes[x];
      if (xn.op != "add" || xn.args.size() < 2) continue;
      for (Id v : xn.free) {
        const Node vn = arena.nodes[v];
        if (vn.op != "var" || !vn.tag.starts_with("output:") || !vn.bounds || vn.bounds->first.denominator() != 1 ||
            vn.bounds->second.denominator() != 1 || vn.bounds->first > vn.bounds->second) continue;
        const Z lo = vn.bounds->first.numerator(), hi = vn.bounds->second.numerator();
        if (hi - lo + 1 > Z(max_points)) continue;
        // Reference Calls over v.
        std::vector<Id> calls;
        for (Id f : ref.args)
          if (arena.nodes[f].op == "call" && std::binary_search(arena.nodes[f].free.begin(), arena.nodes[f].free.end(), v)) calls.push_back(f);
        if (calls.empty()) continue;
        // The restrictions X(k), and a normaliser whose non-constant terms each hold one.
        std::unordered_map<Id, Z> points;
        for (Z k = lo; k <= hi; ++k) { arena.check(); points.emplace(checker.restrict_axis(x, v, arena.constant(Q(k))), k); }
        Id boundary = invalid;
        for (Id b : boundaries) {
          const Node arg = arena.nodes[arena.nodes[b].args[0]];
          size_t held = 0; bool all = true;
          for (Id t : arg.args) {
            if (arena.value(t)) continue;
            const auto &tn = arena.nodes[t];
            // A square: the restriction occurs at least twice among the term's factors.
            bool has = false;
            if (tn.op == "mul")
              for (Id f : tn.args) has |= points.contains(f) && std::count(tn.args.begin(), tn.args.end(), f) >= 2;
            if (has) ++held; else { all = false; break; }
          }
          if (all && held >= 2) { boundary = b; break; }
        }
        if (boundary == invalid) continue;
        // kappa: the common coefficient of X's terms, else 1.
        std::vector<Q> kappas{Q(1)};
        if (!xn.data.empty() && std::all_of(xn.data.begin(), xn.data.end(), [&](const Q &q) { return q == xn.data[0]; }) &&
            xn.data[0] != 1 && xn.data[0] != 0) kappas.insert(kappas.begin(), xn.data[0]);
        for (Id c : calls) {
          for (const Q &kappa : kappas) {
            if (++candidates > max_candidates) return fail("candidate_bound");
            attempted = true;
            const Id target = kappa == 1 ? c : arena.mul({arena.constant(kappa), c});
            bool proved = checker.scalar.equal(target, x);
            J proof = proved ? J("exact_normal_form") : J();
            if (!proved) {
              LinearReductionPattern linear(checker);
              if (auto reduction = linear.prove(target, x); reduction && reduction->replacement == target) {
                proved = true; proof = reduction->receipt;
              } else receipt["declines"].push_back(linear.last_failure);
            }
            if (!proved) {
              // The kernel's own normaliser factors inside X (an rsqrt of an explicit sum, e.g. a key norm) appear in
              // the reference only inside C's body. They are replaced first by the reference's ones where their
              // arguments are proved equal (UnaryReductionComposition: complete linear-reduction proofs of the
              // arguments, then unary congruence), with C's explicit instances (Checker::call_instances; C is their
              // sum) as the source of the reference boundaries; then X is compared with kappa C again.
              if (const auto instances = checker.call_instances(c, max_points); instances && !instances->empty()) {
                const Id probe = checker.normalize(arena.add(std::vector<Id>(*instances)), true);
                UnaryReductionComposition unary(checker);
                Id kernel_side = x;
                if (const auto reduced = unary.rewrite(probe, x); reduced && *reduced != x) kernel_side = checker.normalize(*reduced);
                // Inner sums: the instances hold a nested reduction (e.g. Sum_j S[v, j] k[j]) inside an outer sum that
                // does not depend on the summation index; the kernel spells that outer sum with the nested reduction
                // explicit. Such a kernel sum is replaced by the reference's where a complete proof shows them equal.
                J inner = J::array();
                kernel_side = inner_closures(checker.normalize((*instances)[0], true), kernel_side, inner);
                checker.normalize(reference, true);  // the family's reference vocabulary (C's spec) again
                kernel_side = checker.normalize(kernel_side);
                proved = checker.scalar.equal(target, kernel_side);
                J steps = {{"unary", unary.last_receipt}, {"inner_sums", inner}};
                if (proved) proof = {{"method", "reference_boundaries_then_exact_normal_form"}, {"steps", steps}};
                if (!proved) {
                  LinearReductionPattern linear(checker);
                  if (auto reduction = linear.prove(target, kernel_side); reduction && reduction->replacement == target) {
                    proved = true;
                    proof = {{"method", "reference_boundaries_then_linear_reduction"}, {"steps", steps}, {"then", reduction->receipt}};
                  } else receipt["declines"].push_back("boundaries:" + linear.last_failure);
                }
              } else receipt["declines"].push_back("no_instances");
            }
            if (!proved) continue;
            std::unordered_map<Id, Id> replace{{x, target}};
            for (const auto &[node, k] : points) replace.emplace(node, checker.restrict_axis(target, v, arena.constant(Q(k))));
            const Id rewritten = rebuild(kernel, replace);
            ++arena.stats["shared_normaliser_rewrites"];
            receipt = {{"method", "per_row_terms_replaced_by_a_proved_reference_call"}, {"coordinate", vn.tag},
                       {"points", Z(hi - lo + 1).str()}, {"kappa", kappa.numerator().str() + "/" + kappa.denominator().str()}, {"row_proof", std::move(proof)},
                       {"normaliser", arena.nodes[boundary].op}};
            return rewritten;
          }
        }
        return fail("row_term_not_proved");
      }
    }
    return fail("no_shared_row_terms");
  }

private:
  std::optional<Id> fail(const char *why) { last_failure = why; ++arena.stats[std::string("shared_normaliser_decline_") + why]; return {}; }
  // Inner sums (see the row proof): reference sums R inside an instance whose terms hold a reduction Call and that
  // have at least one Call-free term (anchors); a kernel sum K inside `value` with more terms, holding every anchor
  // with the same coefficient, is replaced by R when a complete proof gives R = K (the exact normal form or a
  // complete linear reduction). At most max_inner_attempts proofs. Exact: each replacement is a proved equality.
  static constexpr size_t max_inner_attempts = 8;
  bool holds_call(Id t) const {
    const auto &n = arena.nodes[t];
    if (n.op == "call") return true;
    if (n.op == "mul") for (Id f : n.args) if (arena.nodes[f].op == "call") return true;
    return false;
  }
  Id inner_closures(Id instance, Id value, J &record) {
    std::vector<Id> sums;
    {
      std::unordered_set<Id> seen; std::vector<Id> todo{instance};
      while (!todo.empty()) {
        arena.check(); const Id id = todo.back(); todo.pop_back();
        if (!seen.insert(id).second) continue;
        const auto &n = arena.nodes[id];
        if (n.op == "call" || n.op == "fold") continue;
        if (n.op == "add" && n.args.size() >= 2 && std::any_of(n.args.begin(), n.args.end(), [&](Id t) { return holds_call(t); }) &&
            std::any_of(n.args.begin(), n.args.end(), [&](Id t) { return !holds_call(t); })) sums.push_back(id);
        for (Id c : n.args) todo.push_back(c);
      }
    }
    if (sums.empty()) return value;
    std::vector<Id> kernel_sums;
    {
      std::unordered_set<Id> seen; std::vector<Id> todo{value};
      while (!todo.empty()) {
        arena.check(); const Id id = todo.back(); todo.pop_back();
        if (!seen.insert(id).second) continue;
        const auto &n = arena.nodes[id];
        if (n.op == "call" || n.op == "fold") continue;
        if (n.op == "add") kernel_sums.push_back(id);
        for (Id c : n.args) todo.push_back(c);
      }
    }
    std::unordered_map<Id, Id> replace;
    size_t attempts = 0;
    for (Id r : sums) {
      const Node rn = arena.nodes[r];
      for (Id k : kernel_sums) {
        if (replace.contains(k)) continue;
        const Node kn = arena.nodes[k];
        if (kn.args.size() <= rn.args.size()) continue;
        bool anchored = true;
        for (size_t i = 0; i < rn.args.size() && anchored; ++i) {
          if (holds_call(rn.args[i])) continue;
          bool found = false;
          for (size_t m = 0; m < kn.args.size() && !found; ++m) found = kn.args[m] == rn.args[i] && kn.data[m] == rn.data[i];
          anchored = found;
        }
        if (!anchored) continue;
        if (++attempts > max_inner_attempts) break;
        bool proved = checker.scalar.equal(r, k);
        if (!proved) {
          LinearReductionPattern linear(checker);
          const auto reduction = linear.prove(r, k);
          proved = reduction && reduction->replacement == r;
          if (!proved) { record.push_back({{"declined", linear.last_failure}}); continue; }
        }
        replace.emplace(k, r);
        record.push_back({{"replaced_terms", kn.args.size()}, {"by_terms", rn.args.size()}});
        ++arena.stats["shared_normaliser_inner_sums"];
        break;
      }
    }
    return replace.empty() ? value : rebuild(value, replace);
  }
  // Bottom-up rebuild of root with `replace` applied; Folds and Calls are kept whole (not descended).
  Id rebuild(Id root, const std::unordered_map<Id, Id> &replace) {
    using Step = Checker::RebuildStep;
    return checker.rebuild_bottom_up(root, [&] { arena.check(); return true; }, [&](Id id) {
      if (const auto r = replace.find(id); r != replace.end()) return Step::to(r->second);
      const auto &n = arena.nodes[id];
      if (n.args.empty() || n.op == "fold" || n.op == "call") return Step::to(id);
      return Step{};
    });
  }
};
} // namespace rg
