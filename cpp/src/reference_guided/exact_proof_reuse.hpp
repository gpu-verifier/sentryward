#pragma once
#include "checker.hpp"

namespace rg {
// One comparison runner owns this bank, so Arena identities and immutable input
// premises never cross runs. These are exact, already-proved equalities, not
// parameterized rules: neither output coordinates nor Fold binders are renamed.
class ExactProofReuse {
  Checker &checker;
  Arena &arena;
  std::unordered_map<Id, Id> certified, memo;
  size_t version = 0, memo_version = 0;
  // Fixed nodes. No visit or memo limit binds, so the memo's contents decide nothing but cost.
  // A node is fixed when it is not certified and all its arguments are fixed: its rewrite is the
  // node itself, computed without any Checker::reapply, so the value depends on nothing but the
  // certificates its traversal reached (the node and its descendants). A plain memo is cleared
  // whole at every new certificate; a fixed entry is instead kept until a new certificate names one
  // of its descendants (or itself): exactly the fixed keys that reach a certified node C (C and its
  // fixed users, through the `users` links recorded when each fixed key was stored) are dropped.
  // Every other fixed key is what a recomputation from an empty memo gives: the same node, no node
  // created. Entries that are not fixed (their value was built by reapply, whose constructors can
  // consult the Arena's existing nodes) stay in `memo` and are cleared at every new certificate, so
  // every reapply runs at the same point, on the same arguments and in the same order as
  // with a plain memo. Certificates recorded since the last rewrite wait in `pending`. Past
  // fixed_entry_limit fixed keys or user_link_limit links the set is cleared (bounded memory).
  std::unordered_set<Id> fixed;
  std::unordered_map<Id, std::vector<Id>> users;
  std::vector<Id> pending;
  size_t user_links = 0;
  static constexpr size_t fixed_entry_limit = size_t(1) << 23, user_link_limit = size_t(1) << 25;
  // Drops `changed` and every fixed key that reaches it. O(dropped keys + their user links).
  void invalidate(Id changed) {
    if (!fixed.contains(changed)) return;
    std::vector<Id> todo{changed};
    while (!todo.empty()) {
      const Id x = todo.back(); todo.pop_back();
      if (!fixed.erase(x)) continue;
      ++arena.stats["exact_proof_reuse_fixed_invalidated"];
      if (auto it = users.find(x); it != users.end()) {
        for (Id u : it->second) if (fixed.contains(u)) todo.push_back(u);
        users.erase(it);
      }
    }
  }
public:
  explicit ExactProofReuse(Checker &owner) : checker(owner), arena(owner.arena) {}
  bool empty() const { return certified.empty(); }
  // Called only after a complete output or exact reduction-coverage equality
  // has a successful certificate. Partial contribution matches are insufficient.
  // Decreasing Id orientation prevents cycles without walking either operand.
  bool record(Id reference, Id kernel) {
    if (reference == kernel) return false;
    if (reference >= kernel || !arena.nodes[reference].facts.finite ||
        !arena.nodes[kernel].facts.finite) {
      ++arena.stats["exact_proof_reuse_orientation_declines"];
      return false;
    }
    auto [it, fresh] = certified.emplace(kernel, reference);
    if (fresh) {
      ++version; ++arena.stats["exact_proof_reuse_certificates"];
      pending.push_back(kernel);
    }
    return fresh;
  }
  std::optional<Id> rewrite(Id root) {
    if (empty()) return root;
    ++arena.stats["exact_proof_reuse_attempts"];
    // Only unresolved outputs call rewrite. Recording thousands of successful
    // outputs therefore does not invalidate the ordinary normalization cache.
    if (memo_version != version) {
      memo.clear(); memo_version = version;
      if (fixed.size() >= fixed_entry_limit || user_links >= user_link_limit) {
        fixed.clear(); users.clear(); user_links = 0;
      }
      for (Id changed : pending) invalidate(changed);
      if (!fixed.empty()) ++arena.stats["exact_proof_reuse_fixed_kept"];
      pending.clear();
    }
    std::unordered_map<Id, Id> local;
    std::unordered_set<Id> local_fixed;  // the local keys that are fixed
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    auto get = [&](Id id) -> std::optional<Id> {
      if (auto it = local.find(id); it != local.end()) return it->second;
      if (fixed.contains(id)) return id;
      if (auto it = memo.find(id); it != memo.end()) return it->second;
      return {};
    };
    auto is_fixed = [&](Id id) { return local_fixed.contains(id) || fixed.contains(id); };
    while (!todo.empty()) {
      arena.check();
      auto [old, ready] = todo.back(); todo.pop_back();
      if (get(old)) continue;
      if (auto it = certified.find(old); it != certified.end()) {
        Id replacement = it->second;
        if (auto value = get(replacement)) {
          local.emplace(old, *value);
          ++arena.stats["exact_proof_reuse_hits"];
        } else {
          todo.emplace_back(old, false);
          todo.emplace_back(replacement, false);
        }
        continue;
      }
      const auto &node = arena.nodes[old];
      if (!ready) {
        todo.emplace_back(old, true);
        for (Id child : node.args) if (!get(child)) todo.emplace_back(child, false);
        continue;
      }
      bool changed = false;
      std::vector<Id> args; args.reserve(node.args.size());
      for (Id child : node.args) {
        Id value = *get(child); args.push_back(value); changed |= value != child;
      }
      // Congruence also works through nonlinear scalar boundaries such as
      // rsqrt. Only their children change; reapply retains operation semantics.
      Id result = old;
      try {
        if (changed) result = checker.reapply(old, args);
      } catch (const Unsupported &) {
        // Equivalent replacements can carry weaker interval metadata. An
        // optional rewriter must not upgrade an unresolved comparison to an
        // importer blocker when an operator needs that missing evidence.
        ++arena.stats["exact_proof_reuse_reapply_declines"];
        return {};
      }
      local.emplace(old, result);
      if (!changed && std::all_of(node.args.begin(), node.args.end(), is_fixed))
        local_fixed.insert(old);
      ++arena.stats["exact_proof_reuse_node_visits"];
    }
    Id result = *get(root);
    for (const auto &[old, value] : local) {
      if (local_fixed.contains(old)) {
        fixed.insert(old);
        for (Id child : arena.nodes[old].args) users[child].push_back(old);
        user_links += arena.nodes[old].args.size();
      } else memo.emplace(old, value);
    }
    return result;
  }
};
} // namespace rg
