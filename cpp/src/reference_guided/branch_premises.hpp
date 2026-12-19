#pragma once
#include "comparison.hpp"
#include "importer.hpp"

namespace rg {

// Rule (decided branch conditions as comparison premises). An input's user branch decision ({"line", "taken",
// "note"}) restricts the analysis to the inputs on which every dynamic visit of that branch takes the decided side:
// the kernel expression is the kernel's output on exactly those inputs, and the result is reported as conditional on
// the decision (analysis_scope). The frontend captures, per visit, the predicate value that takes the decided side
// (ConditionSet, also read by the counterexample probe). Here each captured condition is imported with the kernel
// side's importer rules into the comparison Arena and split into Boolean comparisons that must each hold:
//  - a comparison c required true is the premise c; required false, the premise opposite(c) (eq/ne, lt/ge, le/gt);
//  - a conjunction (the product of 0/1 factors that BitAnd of predicates imports to) required true: each factor;
//  - a negation 1 - x (BitNot of a predicate; De Morgan forms of BitOr) required v: x required 1 - v;
//  - a constant equal to the required value needs nothing.
// Anything else (a disjunction required true, a conjunction required false, a premise that still depends on an index
// or a Fold binder) is not split and adds no premise: using fewer of the decided conditions is a weaker premise, so
// it can only decline a proof (sound); it is counted. A constant that contradicts the required value adds nothing and
// declines every premise (that visit's decision is then not satisfiable; the comparison runs without premises).
// Each premise is a PreparedContext branch premise: the comparison reads it as 1 and its opposite as 0 wherever
// either is built while importing either side (both sides are compared on the same restricted inputs, so the
// conclusion is exactly "equal on every input where the decided conditions hold", the decision's analysis scope).
// Only for the input's user branch decisions with a complete capture (counterexample_scope_unchecked
// "user_branch_decisions" and no unavailable reason); data-branch decisions are never premises.
// Cost: one import of the condition graph (its nodes once: shared nodes are imported once) and O(entries x factors).
inline J addBranchPremises(Arena &a, const ConditionSet &conditions, const J &mapping, PreparedContext &context,
                           const ComparisonOptions &options) {
  J report{{"rule", "decided branch conditions of the input's user branch decisions are premises of the comparison"},
           {"entries", conditions.entries.size()}};
  if (!conditions.unavailable.empty()) {
    report["status"] = "unavailable";
    report["reason"] = conditions.unavailable;
    return report;
  }
  size_t premises = 0, constants = 0, contradicted = 0, unsplit = 0, declined = 0;
  J samples = J::array(), lines = J::array();
  std::set<uint64_t> line_set;
  try {
    Importer cond(a, Document(conditions.document), mapping, "right", context);
    cond.hardware_values = options.kernel_hardware_values;
    cond.range_premise = options.floating_range_premise;
    std::set<Id> added;
    std::vector<Id> order;  // the premises in the order found; added to the context only when all are consistent
    // Split v (required `want`) into premise comparisons; false when some part is not split.
    std::function<bool(Id, bool, unsigned)> split = [&](Id v, bool want, unsigned depth) -> bool {
      if (depth > 64) return false;
      const auto &n = a.nodes[v];
      if (auto value = a.value(v)) {
        if (*value == Q(want ? 1 : 0)) { ++constants; return true; }
        ++contradicted;
        return false;
      }
      if (n.op == "compare" && n.args.size() == 2) {
        static const std::map<std::string, std::string> inverse{{"eq", "ne"}, {"ne", "eq"}, {"lt", "ge"},
                                                                {"ge", "lt"}, {"le", "gt"}, {"gt", "le"}};
        if (!inverse.contains(n.tag)) return false;
        const Id premise = want ? v : a.compare(inverse.at(n.tag), n.args[0], n.args[1]);
        if (auto value = a.value(premise)) return *value == 1 ? (++constants, true) : (++contradicted, false);
        if (a.nodes[premise].op != "compare" || !a.nodes[premise].free.empty()) return false;
        if (added.insert(premise).second) {
          order.push_back(premise);
          if (samples.size() < 8) samples.push_back(a.render(premise, 6));
        }
        return true;
      }
      const auto boolean = [&](Id x) {
        const auto &b = a.nodes[x].bounds;
        return a.nodes[x].facts.finite && b && b->first >= 0 && b->second <= 1;
      };
      // A conjunction: the product of 0/1 factors with coefficient 1 is 1 exactly when every factor is 1.
      if (want && n.op == "mul" && n.data.size() == 1 && n.data[0] == 1 && !n.args.empty() &&
          std::all_of(n.args.begin(), n.args.end(), boolean)) {
        bool all = true;
        for (Id x : n.args) all = split(x, true, depth + 1) && all;
        return all;
      }
      // A negation 1 - x of a 0/1 value x.
      if (n.op == "add" && n.args.size() == 2 && n.data.size() == 2) {
        for (int k = 0; k < 2; ++k)
          if (n.args[k] == a.one && n.data[k] == 1 && n.data[1 - k] == -1 && boolean(n.args[1 - k]))
            return split(n.args[1 - k], !want, depth + 1);
      }
      return false;
    };
    for (const auto &e : conditions.entries) {
      a.check();
      line_set.insert(e.line);
      Id v = invalid;
      try {
        v = cond.edge(cond.import(e.value.node, {}), e.value);
      } catch (const Unsupported &) { ++declined; continue; }
      if (!split(v, e.required, 0)) ++unsplit;
    }
    // All or nothing: a part that is false for every input, or a premise whose opposite is another premise (or a
    // predicate already assumed), makes the decided scope empty, so then no premise is added and the comparison runs
    // as without them.
    if (contradicted) throw Unsupported("a decided branch condition is false for every input");
    for (Id premise : order) {
      const auto &n = a.nodes[premise];
      static const std::map<std::string, std::string> inverse{{"eq", "ne"}, {"ne", "eq"}, {"lt", "ge"},
                                                              {"ge", "lt"}, {"le", "gt"}, {"gt", "le"}};
      const Id opposite = a.compare(inverse.at(n.tag), n.args[0], n.args[1]);
      if (added.contains(opposite) || context.predicates.contains(opposite) || context.refuted.contains(premise))
        throw Unsupported("inconsistent decided branch conditions");
    }
    for (Id premise : order) context.add_branch_premise(a, premise);
    premises = order.size();
  } catch (const Unsupported &u) {
    report["status"] = "declined";
    report["reason"] = u.what();
    return report;
  }
  for (uint64_t line : line_set) lines.push_back(line);
  report["status"] = "applied";
  report["lines"] = lines;
  report["premises"] = premises;
  report["constant_parts"] = constants;
  report["unsplit_entries"] = unsplit;
  report["contradicted_parts"] = contradicted;
  report["import_declined_entries"] = declined;
  report["premise_samples"] = samples;
  return report;
}

}  // namespace rg
