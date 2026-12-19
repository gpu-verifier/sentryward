#pragma once
#include "checker.hpp"
#include "linear_reduction_pattern.hpp"

namespace rg {

// Rule (arms of an exclusive scatter against a reference masked sum). The kernel value
// is sum_i select(c_i, v_i, 0) (an exclusive chain of scattered stores over a zero cell, made a sum by
// InjectiveSelectChains::exclusive_sum), and the reference value is one Sum Call whose members (its spec's body
// instantiated at each index k, Checker::instantiate_body) are select(c'_k, w_k, 0) or exactly 0. When the member
// conditions are exactly the kernel's conditions (the same Arena nodes, each used once on each side), the two sums
// are equal term by term as soon as v_i = w_k for each pair with c_i = c'_k: select(c, v, 0) = select(c, w, 0)
// whenever v = w. Each arm pair is proved on its own by the exact normal form or a complete linear reduction proof
// (the reference arm's Calls with the family's reference vocabulary). Exact: the Call denotes the sum of its
// members, and nothing else is assumed (the conditions need not be exclusive on the reference side). Declines on any
// other shape: a member that is not a zero-armed Select, a condition without its partner, or an arm pair not proved.
// Cost: one instantiation per member (at most the arm bound of the chain), one condition lookup each, and at most
// one exact equality and one linear-reduction proof per arm pair.
struct ExclusiveArms {
  Checker &checker;
  std::string last_failure;
  explicit ExclusiveArms(Checker &c) : checker(c) {}

  std::optional<J> prove(Id reference, const std::vector<std::pair<Id, Id>> &arms) {
    Arena &a = checker.arena;
    const auto &call = a.nodes[reference];
    if (call.op != "call" || call.data.size() != 1 || call.data[0].denominator() != 1 || call.data[0] < 0 ||
        call.data[0] >= Q(checker.specs.size()))
      return decline("reference_not_one_call");
    const Id sid = call.data[0].numerator().convert_to<Id>();
    const Spec &spec = checker.specs[sid];
    if (spec.maximum || spec.count <= 0 || spec.count > Z(arms.size() + 4096) || call.args.size() + 1 != spec.slots)
      return decline("reference_call_not_a_small_sum");
    std::vector<Id> cap(spec.slots, invalid);
    for (size_t slot = 0, parameter = 0; slot < spec.slots; ++slot)
      cap[slot] = slot == spec.axis ? invalid : call.args[parameter++];
    std::unordered_map<Id, Id> members;  // condition -> reference arm
    for (Z k = 0; k < spec.count; ++k) {
      a.check();
      cap[spec.axis] = a.constant(Q(k));
      const Id member = checker.instantiate_body(spec.pattern, cap);
      if (member == invalid) return decline("member_not_instantiated");
      if (member == a.zero) continue;
      const auto &m = a.nodes[member];
      if (m.op != "select" || m.args.size() != 3 || m.args[2] != a.zero) return decline("member_not_a_zero_armed_select");
      if (!members.emplace(m.args[0], m.args[1]).second) return decline("repeated_member_condition");
    }
    if (members.size() != arms.size()) return decline("member_and_arm_counts_differ");
    J pairs = J::array();
    for (const auto &[condition, value] : arms) {
      const auto found = members.find(condition);
      if (found == members.end()) return decline("arm_condition_not_a_member_condition");
      const Id expected = found->second;
      if (checker.scalar.equal(expected, value)) { pairs.push_back("exact_normal_form"); continue; }
      LinearReductionPattern linear(checker);
      if (auto reduction = linear.prove(expected, value)) {
        pairs.push_back(reduction->receipt.value("method", "linear_reduction"));
        continue;
      }
      return decline("arm_not_proved: " + linear.last_failure);
    }
    ++a.stats["exclusive_arm_proofs"];
    return J{{"method", "reference_members_and_kernel_arms_under_the_same_conditions"}, {"arms", arms.size()},
             {"arm_proofs", std::move(pairs)}};
  }

private:
  std::optional<J> decline(std::string reason) {
    last_failure = std::move(reason);
    return std::nullopt;
  }
};

}  // namespace rg
