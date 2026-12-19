#pragma once
#include "linear_reduction_pattern.hpp"

namespace rg {

// Rule (the output's own row as a family instance). The row-parametric pass rewrites shared sums
// only (product factors used at least twice, arguments of unary numeric nodes). An output is often
// a scalar shell times its own output row, a sum used once (an operand of the root product). Where
// the reference registers that row's reduction under another spelling than the family's spec (a
// row coordinate with a constant offset gives other nested specs and another slot order), the final
// direct proof finds no group for it. Each sum operand of the rewritten root (or the root itself) is
// then replaced by C(j) of an already proved family exactly as close_row replaces a shared sum: only
// when it is node for node the family's template instance L(j) at a row j inside the family's
// domain, so the replacement is the family theorem L(j) = C(j) at j. No theorem is proved here, and
// the caller compares the rewritten value again. Cost: per root operand and proved family one
// memoized row proposal (node budget) and one template instantiation (structure budget).
inline auto LinearReductionPattern::close_root_rows(Id root) -> Id {
  const std::string root_op = arena.nodes[root].op;
  const bool product = root_op == "mul" && arena.nodes[root].data.size() == 1;
  std::vector<Id> operands = product ? arena.nodes[root].args : std::vector<Id>{root};
  bool changed = false;
  for (Id &x : operands) {
    if (arena.nodes[x].op != "add" || !arena.nodes[x].facts.finite) continue;
    const size_t arity = arena.nodes[x].args.size();
    for (size_t index = 0; index < families.size(); ++index) {
      Family &f = families[index];
      if (f.closed == invalid) continue;
      const Id shape = f.rows->left_template();
      if (arena.nodes[shape].op != "add" || arena.nodes[shape].args.size() != arity) continue;
      std::optional<Id> row;
      try { row = row_coordinate(index, x); } catch (const Unsupported &) { row.reset(); }
      if (!row) continue;
      const bool instance = f.rows->matches_reference_identity(x, {*row});
      structure_tick(f.rows->last_visits);
      if (!instance) continue;
      const Id replacement = checker.restrict_axis(f.closed, f.axis, *row);
      if (arena.depends(replacement, f.axis) || !arena.nodes[replacement].facts.finite) continue;
      ++f.instances; ++arena.stats["linear_reduction_parametric_root_row_instances"];
      x = replacement; changed = true;
      break;
    }
  }
  if (!changed) return root;
  return product ? checker.reapply(root, operands) : operands.front();
}

} // namespace rg
