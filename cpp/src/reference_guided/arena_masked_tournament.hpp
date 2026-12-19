#pragma once
#include "core.hpp"

namespace rg {
// Top-k selection with several excluded indices. Round j of a top-k (j >= 2) compares choice values
// in which the j-1 earlier winners are masked:
//   w_d = select(G_{j-1} == d, c, ... select(G_1 == d, c, u_d)),  G_i = first_argmax of round i,
// c < 0 a constant sentinel, u_d >= 0 the value itself. The one-exclusion rules (arena_maximum.hpp:
// masked_leaf, payload_tournament_select; Importer::gathered_at_argmax) cover j = 2; these
// generalize them to any number of masks. Every mask G == d excludes at most one index, so among
// more distinct indices than masks at least one member is unmasked, hence its w is its u >= 0 and
// the maximum is attained only at unmasked members.

// w = select(G_1 == d, c_1, select(G_2 == d, c_2, ... u)) with one constant index d, every G_i a
// first_argmax node, every c_i < 0 a constant, and u (not such a mask) finite and nonnegative: the
// masks (outermost first) and u. Empty for an unmasked value. O(masks).
inline auto Arena::multi_masked_leaf(Id w) -> std::optional<MultiMaskedLeaf> {
  MultiMaskedLeaf leaf;
  Id x = w;
  while (const auto masked = masked_leaf(x)) {
    if (masked->mask >= 0 || (!leaf.argmaxes.empty() && masked->index != leaf.index)) break;
    leaf.index = masked->index;
    leaf.argmaxes.push_back(masked->argmax);
    x = masked->payload;
    if (leaf.argmaxes.size() > multi_mask_limit) return {};
  }
  if (leaf.argmaxes.empty() || !nodes[x].facts.finite || !nodes[x].facts.nn) return {};
  leaf.payload = x;
  return leaf;
}

// Whether `payload` equals the maximum M of `compared` (a max/masked_max tree over its leaves, or a
// leaf) wherever M >= 0. Holds when payload is `compared` itself or another max spelling of the same
// leaves; for one masked leaf w (multi_masked_leaf) when payload is its u (w >= 0 means w = u); and for
// a payload tournament select(p, PY, PX) with p a max selection between Y and X (max_selection_operands:
// the then arm where Y > X, the else arm where X > Y) whose leaves together are compared's, when PY
// does so for Y and PX for X: where M >= 0 the selected side's maximum is M (on a tie both are M).
// Bounded by depth and the leaf sets visited.
inline auto Arena::carries_nonnegative_maximum(Id payload, Id compared, unsigned depth) -> bool {
  if (payload == compared) return true;
  if (depth > multi_mask_limit) return false;
  const auto leaves = max_leaves(compared);
  const auto &n = nodes[payload];
  if ((n.op == "max" || n.op == "masked_max") && max_leaves(payload) == leaves) return true;
  if (leaves.size() == 1) {
    const auto masked = multi_masked_leaf(compared);
    return masked && masked->payload == payload;
  }
  if (n.op != "select" || n.args.size() != 3) return false;
  const auto operands = max_selection_operands(n.args[0]);
  if (!operands) return false;
  const auto [x, y] = *operands;
  auto both = max_leaves(x);
  for (Id leaf : max_leaves(y)) if (!both.insert(leaf).second) return false;
  return both == leaves && carries_nonnegative_maximum(n.args[1], y, depth + 1) &&
         carries_nonnegative_maximum(n.args[2], x, depth + 1);
}

// Rule (payload tournament, several masks): select(p, PY, PX) with p a max selection between X and Y
// over disjoint leaf sets, PY carrying Y's maximum where it is >= 0 and PX X's
// (carries_nonnegative_maximum), is max(X, Y) when that maximum is surely >= 0: every leaf is a masked
// leaf (distinct indices) or a finite nonnegative unmasked value, and there is an unmasked leaf or more
// leaves than distinct mask nodes. Then the selected side is the side attaining the maximum (or a tie),
// whose payload is that maximum. Smaller sets keep their select (checked again inside a later merge).
// Exact; O(leaves x masks) per merge plus the bounded payload check.
inline auto Arena::multi_mask_payload_tournament_select(Id p, Id a, Id b) -> std::optional<Id> {
  const auto operands = max_selection_operands(p);
  if (!operands) return {};
  const auto [x, y] = *operands;
  if (a == y && b == x) return {};
  auto leaves = max_leaves(y);
  for (Id leaf : max_leaves(x)) if (!leaves.insert(leaf).second) return {};
  std::set<Id> masks; std::set<Q> indices; bool unmasked = false;
  for (Id leaf : leaves) {
    if (!nodes[leaf].facts.finite) return {};
    if (const auto masked = multi_masked_leaf(leaf)) {
      if (!indices.insert(masked->index).second) return {};
      masks.insert(masked->argmaxes.begin(), masked->argmaxes.end());
    } else if (nodes[leaf].facts.nn) unmasked = true;
    else return {};
  }
  if (masks.empty() || (!unmasked && leaves.size() <= masks.size())) return {};
  if (!carries_nonnegative_maximum(a, y) || !carries_nonnegative_maximum(b, x)) return {};
  ++stats["multi_mask_payload_tournament_maxima"];
  return tournament_maximum(x, y);
}
// The sign facts (positive, nonnegative) of the maximum of masked leaves with several masks: with more
// leaves (distinct indices) than distinct mask nodes one leaf is unmasked, so the maximum is at least its u,
// positive or nonnegative when every u is. Empty unless every leaf is such a masked leaf. O(leaves x masks).
inline auto Arena::multi_masked_maximum_sign(const std::set<Id> &leaves) -> std::optional<std::pair<bool,bool>> {
  std::set<Id> masks; std::set<Q> indices; bool pos = true;
  for (Id leaf : leaves) {
    const auto masked = multi_masked_leaf(leaf);
    if (!masked || !indices.insert(masked->index).second) return {};
    masks.insert(masked->argmaxes.begin(), masked->argmaxes.end());
    pos = pos && nodes[masked->payload].facts.pos;
  }
  if (leaves.size() <= masks.size()) return {};
  ++stats["multi_mask_maximum_sign_facts"];
  return std::pair(pos, true);
}
} // namespace rg
