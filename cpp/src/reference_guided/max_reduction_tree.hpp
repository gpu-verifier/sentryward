#pragma once
#include "checker.hpp"
#include <functional>
#include <memory>
#include <unordered_set>

namespace rg {

// Rule (maximum tree = Max reduction).
//
// A reference reduction C = call(sid, params) of a Max spec with count n denotes max_{k < n} B(params, k), B the
// spec's body. A kernel computes the same maximum as a tree: max nodes and Max Folds (a thread's running maximum
// over a strided loop) whose leaves are the elements, combined across lanes in a butterfly or through shared
// memory, often with a constant seed (0, -inf, -FLT_MAX). Max is associative, commutative and idempotent over the
// totally ordered real values of the ideal-real model, so a tree X whose leaf set (constants aside) contains every
// instance B(params, k), k < n, is max(C, other leaves, constants); when the other leaves are none and the
// constants are dominated, it is C itself.
//
// Exactness and its conditions:
//  - +0 and -0 are one real value: a kernel's max.f32 / fmax may return either zero
//    where the reference's amax returns the other; both are the real maximum 0.
//  - NaN: every leaf and every instance must be proved finite (facts.finite). The ideal-real input model has no
//    NaN or infinite inputs, so neither max.f32 (returns the non-NaN operand) nor max.NaN.f32 (returns NaN)
//    ever sees a NaN here, and both are the real maximum. A leaf not proved finite declines the tree.
//  - No sampling and no reassociation of anything but max: the tree's leaves are enumerated exactly (a Fold Max
//    of count m over binder j contributes its body at j = 0..m-1, rebuilt with the binder fixed by
//    restrict_axis, a point of the binder's own domain), the reference's n instances are instantiated exactly
//    (Checker::instantiate_body, the same instantiation the body matcher uses), and both are compared as Arena
//    nodes (hash-consed canonical forms; Checker::canonicalize on both). Missing instances decline.
//
// Complexity: per (call, tree) pair, O(n x body + leaves x leaf size); leaves are the stored nodes of the tree plus
// the unrolled Fold Max bodies (the tree's logical elements, not threads). Results are cached per pair and per
// tree for the whole comparison, so families that share a tree (the rows of one block amax) reuse one proof. The
// walk of the optimized value is O(nodes). Bounded by work_bounds.
class MaxReductionTree {
  Checker &checker;
  Arena &arena;
  size_t work = 0, limit;
  // The rules' scope. base_scope (the narrow scope): at most the first 16 Max Calls of the reference value in
  // discovery order are targets, leaves and instances are compared as canonical nodes (no orientation), no selection
  // chain is split, and an inactive clamp's divisor is the first reciprocal factor, C or max(constants, C) with C one
  // of those targets. Otherwise the extended scope (every Max Call, sorted; oriented equalities; split selection
  // chains; a scaled divisor chosen among the reciprocal factors). The comparison's max-tree route tries the base
  // scope first and the extended one only when the base candidate is not proved equal (comparison.cpp), so a family
  // the base scope proves is proved by the narrow scope's computation alone. Each scope keeps its own caches (an
  // instance each).
  const bool base_scope;
  std::vector<Id> base_targets;  // base scope: the targets of the current rewrite (inactive_clamp reads them)
  struct Miss { std::string why; };
  // terms: the oriented canonical leaves (compared with the instances); descend: the canonical leaves, where the
  // rewrite looks for further trees (nodes of the value).
  // split: terms with their constant selection chains split (split_chain); the same set when no term has one.
  struct Shell { std::set<Id> terms, split; std::vector<Id> descend; std::vector<Id> constants; size_t unrolled = 0, masked = 0; };
  // Rule (masked leaves and instances). A causal or padded maximum masks a key with -inf:
  // the reference's amax of where(keep, s, -inf) has the instances select(k <= r, s_k, -inf), a kernel's tree the
  // leaves select(r <= k - 1, -inf, s_k). Such a value is s where the mask fails and -inf (the identity of max) where
  // it holds; max over the extended reals {finite} + {-inf} is still associative, commutative and idempotent, so a
  // tree whose leaf set contains every instance is the Call (prove). Both spellings are brought to one
  // form select(M, -inf, y), M the condition under which the value is -inf: select(c, y, -inf) is
  // select(not c, -inf, y), with not c the complementary comparison (Arena::complement_comparison: eq/ne, lt/ge, le/gt) of the
  // same operands, built by Arena::compare (exact for finite operands: no NaN; integer strictness and affine forms
  // normalized by the same constructor for both sides), then Checker::canonicalize. Accepted only for a Select
  // whose one arm is -inf and other arm finite, with a comparison of finite operands as the condition (when the
  // -inf arm is the else arm); anything else declines. A value that is -inf itself (a mask decided by
  // the bounds) contributes nothing: it is dropped from leaves and instances. The extended scope only (the base
  // scope declines a non-finite leaf). Exact. O(leaf size) per masked leaf or instance.
  Id masked_leaf(Id x) {
    const Id c = checker.canonicalize(x);
    if (c == invalid) return invalid;
    if (arena.neginf(c)) return c;
    const Node n = arena.nodes[c];  // a copy: the constructors below grow the node store
    if (n.op != "select" || n.args.size() != 3) return invalid;
    const bool first = arena.neginf(n.args[1]), second = arena.neginf(n.args[2]);
    if (first == second) return invalid;
    const Id value = first ? n.args[2] : n.args[1];
    if (!arena.nodes[value].facts.finite) return invalid;
    if (first) { ++arena.stats["max_reduction_masked_leaves"]; return c; }
    const Node p = arena.nodes[n.args[0]];
    if (p.op != "compare" || p.args.size() != 2 || !p.data.empty() || !arena.nodes[p.args[0]].facts.finite ||
        !arena.nodes[p.args[1]].facts.finite) return invalid;
    if (!Arena::valid_comparison(p.tag)) return invalid;
    const Id negated = arena.compare(Arena::complement_comparison(p.tag), p.args[0], p.args[1]);
    const Id rebuilt = checker.canonicalize(arena.select(negated, n.args[2], value));
    if (rebuilt == invalid) return invalid;
    if (arena.neginf(rebuilt)) return rebuilt;
    const auto &m = arena.nodes[rebuilt];
    if (m.op != "select" || m.args.size() != 3 || !arena.neginf(m.args[1]) || !arena.nodes[m.args[2]].facts.finite) return invalid;
    ++arena.stats["max_reduction_masked_leaves"];
    return rebuilt;
  }
  // Rule (a selection chain of ordered constants is a maximum): an index tournament keeps,
  // per thread, i = c_1 ? k_1 : (c_2 ? k_2 : ... : L) over its columns in decreasing order, where the reference takes
  // the maximum of where(c_j, k_j, L) (the largest column holding the maximum). For x = select(c, k, B) with k a
  // constant and B a selection tree whose arms are all constants in [L, k], L the least of them:
  // x = max(select(c, k, L), B), because where c holds max(k, B) = k (B <= k) and elsewhere max(L, B) = B (B >= L).
  // Applied to B again while its else arm is not a constant. Exact. O(chain length x arms).
  void split_chain(Id x, std::set<Id> &out) {
    for (;;) {
      charge();
      const auto &n = arena.nodes[x];
      std::optional<Q> k;
      if (n.op == "select" && n.args.size() == 3) k = arena.value(n.args[1]);
      if (!k || arena.value(n.args[2])) { out.insert(orient(checker.canonicalize(x))); return; }
      // The constant arms of B (every leaf of its selection tree must be a constant).
      std::optional<Q> low;
      bool constants = true;
      std::vector<Id> todo{n.args[2]};
      std::unordered_set<Id> seen;
      while (!todo.empty() && constants) {
        charge();
        const Id y = todo.back(); todo.pop_back();
        if (!seen.insert(y).second) continue;
        if (const auto v = arena.value(y)) {
          if (*v > *k) constants = false;
          else if (!low || *v < *low) low = *v;
          continue;
        }
        const auto &m = arena.nodes[y];
        if (m.op != "select" || m.args.size() != 3) { constants = false; break; }
        todo.push_back(m.args[1]); todo.push_back(m.args[2]);
      }
      if (!constants || !low) { out.insert(orient(checker.canonicalize(x))); return; }
      out.insert(orient(checker.canonicalize(arena.select(n.args[0], n.args[1], arena.constant(*low)))));
      ++arena.stats["max_reduction_split_selection_chains"];
      x = n.args[2];
    }
  }
  std::unordered_map<Id, std::shared_ptr<const Shell>> shells;           // null: the tree declines
  std::unordered_map<Id, std::shared_ptr<const std::set<Id>>> instances;  // successful enumerations only
  std::map<std::pair<Id, Id>, Id> proofs;                                 // (call, tree) -> replacement or invalid
  size_t replaced = 0, instance_count = 0, leaf_count = 0, masked_count = 0;
  size_t argmax_values = 0, inactive_clamps = 0;
  std::map<std::pair<Id, Id>, Id> argmax_value_cache;  // (max node, first_argmax) -> value at the argmax or invalid
  std::unordered_map<Id, bool> clamp_cache;            // clamp node -> inactive
  // Rule (barren subgraphs of the rewrite walks; cost only). The two walks of rewrite()
  // (the max-tree walk and the inactive-clamp walk) visit every node of a family's value, and the families of
  // one comparison share most of their nodes (the lane values of a row). What a walk does below a node x is a
  // function of x, the walk's target list and the caches of this instance (proofs, shells, clamp_cache), which
  // never change once filled: the trees it reaches, the proof of each against the targets in order, the leaves
  // it descends into. So when a completed walk replaced nothing below x (no tree, no clamp), every later walk
  // with the same target list replaces nothing below x either, and may skip x. A skipped node's subgraph adds
  // no replacement; the memo keeps whether it holds a max shell, so the "no_max_tree" / "no_tree_covers_a_
  // reduction" failure is the same. The walks record, per visited node, the nodes they pushed; after a walk
  // that ran to its end, a post-order pass over that record marks the nodes whose recorded subgraph has no
  // replacement (a cycle or a node the record does not know marks nothing). Replacements, the walk order of
  // the nodes that are visited, and every cached result are unchanged: the result is the same value. Cost:
  // O(visited nodes + pushed edges) per walk for the record, the same order as the walk; skipped subgraphs
  // cost O(1). At most 2^22 memo entries per instance (then nothing more is marked). Counter:
  // max_reduction_walk_barren_skips (skipped nodes of both walks).
  struct WalkRecord {
    struct Visit { bool shell = false, replaced = false; size_t first = 0, count = 0; };
    std::unordered_map<Id, Visit> visits;
    std::vector<Id> children;
    void begin(Id x, bool shell) { visits[x] = Visit{shell, false, children.size(), 0}; }
    void push(Id x, const Id *first, const Id *last) {
      children.insert(children.end(), first, last);
      visits[x].count += size_t(last - first);
    }
  };
  using WalkMemo = std::unordered_map<Id, bool>;  // barren node -> its subgraph holds a max shell
  std::map<std::vector<Id>, WalkMemo> tree_walks, clamp_walks;
  size_t walk_memo_entries = 0;
  void mark_barren(const WalkRecord &record, WalkMemo &memo) {
    struct Flags { bool tree = false, replacement = false; };
    std::unordered_map<Id, Flags> flags;
    std::unordered_set<Id> open;
    for (const auto &[root, visit] : record.visits) {
      if (flags.contains(root)) continue;
      std::vector<std::pair<Id, size_t>> stack{{root, 0}};
      open.insert(root);
      while (!stack.empty()) {
        auto &[x, next] = stack.back();
        const auto &v = record.visits.at(x);
        if (next < v.count) {
          const Id y = record.children[v.first + next++];
          if (flags.contains(y)) continue;
          if (record.visits.contains(y)) {
            if (!open.insert(y).second) return;  // a cycle: mark nothing
            stack.emplace_back(y, 0);
            continue;
          }
          if (memo.contains(y)) continue;
          return;  // pushed but neither visited nor barren: mark nothing
        }
        Flags f{v.shell, v.replaced};
        for (size_t i = 0; i < v.count; ++i) {
          const Id y = record.children[v.first + i];
          if (auto it = flags.find(y); it != flags.end()) { f.tree |= it->second.tree; f.replacement |= it->second.replacement; }
          else f.tree |= memo.at(y);
        }
        flags.emplace(x, f);
        open.erase(x);
        stack.pop_back();
      }
    }
    for (const auto &[x, f] : flags)
      if (!f.replacement && walk_memo_entries < (size_t(1) << 22) && memo.emplace(x, f.tree).second) ++walk_memo_entries;
  }
  void charge(size_t amount = 1) {
    arena.check();
    if (amount > limit - std::min(work, limit)) { sentryward::work_bounds::Hit(); throw Miss{"work_budget"}; }
    work += amount;
  }
  // Rule (equality is symmetric): leaves and instances are compared as nodes after their
  // canonical form, and an equality test is spelled x == m by one side (torch.where(x == m, ...)) and m == x by the
  // other (a kernel retiring the values equal to its running maximum). The oriented form rebuilds every eq / ne
  // comparison with its operands ordered by node id (Arena::compare, the same value: a == b iff b == a, also for
  // NaN, whose comparisons are all false either way), other nodes by their constructors (Checker::reapply); Fold
  // bodies are kept. Used only for membership of leaves in the instance set; both sides get it. O(nodes), memoized
  // for the whole comparison.
  std::unordered_map<Id, Id> oriented;
  Id orient(Id root) {
    if (base_scope) return root;  // canonical nodes as they are (base scope)
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    while (!todo.empty()) {
      auto [id, ready] = todo.back(); todo.pop_back();
      if (oriented.contains(id)) continue;
      const auto &n = arena.nodes[id];
      if (n.args.empty() || n.op == "fold") { oriented.emplace(id, id); continue; }
      if (!ready) {
        charge();
        todo.emplace_back(id, true);
        for (Id y : n.args) if (!oriented.contains(y)) todo.emplace_back(y, false);
        continue;
      }
      std::vector<Id> args;
      bool changed = false;
      for (Id y : n.args) { args.push_back(oriented.at(y)); changed |= args.back() != y; }
      Id out = id;
      if (n.op == "compare" && args.size() == 2 && n.data.empty() && (n.tag == "eq" || n.tag == "ne") &&
          (changed || args[0] > args[1])) {
        if (args[0] > args[1]) { std::swap(args[0], args[1]); ++arena.stats["max_reduction_oriented_equalities"]; }
        out = arena.compare(n.tag, args[0], args[1]);
      } else if (changed) out = checker.reapply(id, args);
      if (out == invalid) out = id;
      oriented.emplace(id, out);
    }
    return oriented.at(root);
  }
  bool max_shell(Id x) const {
    const auto &n = arena.nodes[x];
    return n.op == "max" || (n.op == "fold" && n.tag == "Max" && n.args.size() == 2 && n.data.size() == 2);
  }
  // A Max spec Call of the reference with a finite value: a target.
  bool target(Id x) const {
    const auto &n = arena.nodes[x];
    if (n.op != "call" || n.data.size() != 1 || n.data[0].denominator() != 1 || n.data[0] < 0 ||
        n.data[0] >= Q(checker.specs.size()) || !n.facts.finite) return false;
    const auto &s = checker.specs[n.data[0].numerator().convert_to<Id>()];
    return s.maximum && s.count > 0 && n.args.size() + 1 == s.slots;
  }
  std::shared_ptr<const Shell> shell(Id root) {
    if (auto it = shells.find(root); it != shells.end()) return it->second;
    auto out = std::make_shared<Shell>();
    const size_t leaf_limit = sentryward::work_bounds::RouteBound<size_t>(size_t(1) << 16);
    std::vector<Id> todo{root};
    std::unordered_set<Id> seen;
    bool ok = true;
    while (!todo.empty() && ok) {
      charge();
      const Id x = todo.back(); todo.pop_back();
      if (!seen.insert(x).second) continue;
      const auto &n = arena.nodes[x];
      if (arena.neginf(x)) continue;
      if (arena.value(x)) { out->constants.push_back(x); continue; }
      if (n.op == "max") { charge(n.args.size()); todo.insert(todo.end(), n.args.begin(), n.args.end()); continue; }
      if (n.op == "fold" && n.tag == "Max" && n.args.size() == 2 && n.data.size() == 2 &&
          n.data[0].denominator() == 1 && n.data[1].denominator() == 1 && n.data[1] >= 0) {
        const Id binder = n.data[0].numerator().convert_to<Id>();
        const Z count = n.data[1].numerator();
        const auto &var = arena.nodes[binder];
        // The binder ranges over [0, count): each fixed value is a point of its declared domain.
        if (var.op != "var" || !var.bounds || var.bounds->first != 0 || var.bounds->second != Q(count - 1) ||
            count > Z(leaf_limit)) { sentryward::work_bounds::Hit(); ok = false; break; }
        todo.push_back(n.args[0]);
        const Id body = n.args[1];
        for (Z j = 0; j < count; ++j) {
          charge(4);
          const Id element = checker.canonicalize(checker.restrict_axis(body, binder, arena.constant(Q(j))));
          if (element == invalid) { ok = false; break; }
          todo.push_back(element);
          ++out->unrolled;
        }
        continue;
      }
      if (!n.facts.finite) {
        // Masked leaves (rule masked_leaf below): the extended scope only.
        const Id masked = base_scope ? invalid : masked_leaf(x);
        if (masked == invalid) { ok = false; break; }
        if (arena.neginf(masked)) continue;
        out->terms.insert(orient(masked));
        out->descend.push_back(masked);
        out->split.insert(orient(masked));
        ++out->masked;
        if (out->terms.size() > leaf_limit) { sentryward::work_bounds::Hit(); ok = false; break; }
        continue;
      }
      const Id term = checker.canonicalize(x);
      out->terms.insert(orient(term));
      if (!base_scope) {
        out->descend.push_back(term);
        split_chain(term, out->split);
      }
      if (out->terms.size() > leaf_limit) { sentryward::work_bounds::Hit(); ok = false; break; }
    }
    // Base scope: the rewrite descends the leaves in the set's order, and nothing is split.
    if (ok && base_scope) { out->descend.assign(out->terms.begin(), out->terms.end()); out->split = out->terms; }
    std::shared_ptr<const Shell> result = ok ? std::shared_ptr<const Shell>(std::move(out)) : nullptr;
    shells.emplace(root, result);
    return result;
  }
  // The reference body at one point (every slot a captured value, the axis a constant) where
  // Checker::instantiate_body declines because an intermediate coordinate node does not exist yet: an
  // index_xor of two constants is their XOR (the exact value of the bitwise operation on [0, 2^bits)), a
  // selection whose condition is constant is its taken arm, coordinate recipes are evaluated as
  // instantiate_body does, the other operators are rebuilt by their Arena constructors (add, mul, idiv, imod,
  // compare, abs, Calls through Checker::call). A read must already exist
  // in the Arena (it is an element the kernel reads): otherwise invalid. O(pattern nodes).
  Id instantiate_at_point(Id root, const std::vector<Id> &cap) {
    std::unordered_map<Id, Id> memo;
    std::function<Id(Id, unsigned)> visit = [&](Id id, unsigned depth) -> Id {
      if (sentryward::work_bounds::DeeperThan(depth, 128u) || sentryward::work_bounds::Over(memo.size(), size_t(2048))) return invalid;
      if (auto it = memo.find(id); it != memo.end()) return it->second;
      const auto &n = checker.patterns.nodes[id];
      Id out = invalid;
      if (n.op == "slot") {
        const size_t j = n.data[0].numerator().convert_to<size_t>();
        return j < cap.size() ? cap[j] : invalid;
      }
      auto slot = [&](size_t j) { return j < cap.size() ? cap[j] : invalid; };
      auto index = [&](size_t j) { return n.data[j].numerator().convert_to<size_t>(); };
      // Coordinate recipes as Checker::instantiate_body builds them.
      if (n.op == "affine_slot" || n.op == "affine_param" || n.op == "derived_coordinate") {
        const Id axis = slot(index(0));
        if (axis == invalid) return invalid;
        if (n.op == "affine_slot") out = arena.add({arena.mul({arena.constant(n.data[1]), axis}), arena.constant(n.data[2])});
        else if (n.op == "affine_param") {
          const Id residual = slot(index(1));
          if (residual == invalid) return invalid;
          out = arena.add({arena.mul({arena.constant(n.data[2]), axis}), residual});
        } else out = CoordinateRelations::evaluate(arena, axis, n.data);
        memo.emplace(id, out);
        return out;
      }
      if (n.op == "select" && n.args.size() == 3) {
        const Id c = visit(n.args[0], depth + 1);
        if (c == invalid) return invalid;
        if (const auto v = arena.value(c)) out = visit(n.args[*v != 0 ? 1 : 2], depth + 1);
        else {
          const Id x = visit(n.args[1], depth + 1), y = visit(n.args[2], depth + 1);
          if (x != invalid && y != invalid) out = arena.select(c, x, y);
        }
        memo.emplace(id, out);
        return out;
      }
      std::vector<Id> xs;
      for (Id child : n.args) { const Id v = visit(child, depth + 1); if (v == invalid) return invalid; xs.push_back(v); }
      if (n.op == "const") out = arena.constant(n.data[0]);
      else if (n.op == "coordinate_sum") {
        std::vector<Id> terms{arena.constant(n.data[2])};
        if (n.data[1] >= 0) { const Id v = slot(index(1)); if (v == invalid) return invalid; terms.push_back(v); }
        for (size_t j = 0; j < xs.size(); ++j) terms.push_back(arena.mul({arena.constant(n.data[3 + j]), xs[j]}));
        out = arena.add(terms);
      } else if (n.op == "add" || n.op == "add_raw") {
        for (size_t j = 0; j < xs.size(); ++j) xs[j] = arena.mul({arena.constant(n.data[j]), xs[j]});
        out = arena.add(xs);
      } else if (n.op == "mul") { xs.push_back(arena.constant(n.data[0])); out = arena.mul(xs); }
      else if ((n.op == "idiv" || n.op == "imod") && xs.size() == 1 && n.data.size() == 1 &&
               n.data[0].denominator() == 1 && n.data[0] > 0)
        out = n.op == "idiv" ? arena.idiv(xs[0], n.data[0].numerator()) : arena.imod(xs[0], n.data[0].numerator());
      else if (n.op == "index_xor" && xs.size() == 2 && n.data.size() == 1) {
        const auto i = arena.value(xs[0]), m = arena.value(xs[1]);
        const unsigned bits = n.data[0].numerator().convert_to<unsigned>();
        if (i && m && i->denominator() == 1 && m->denominator() == 1 && *i >= 0 && *m >= 0 &&
            *i < Q(pow2(bits)) && *m < Q(pow2(bits))) {
          const Z x = i->numerator() ^ m->numerator();
          out = arena.constant(Q(x));
        } else if (auto r = index_xor(arena, xs[0], xs[1], bits)) out = *r;
      } else if (n.op == "compare" && xs.size() == 2) out = arena.compare(n.tag, xs[0], xs[1]);
      else if (n.op == "abs" && xs.size() == 1) out = arena.absolute(xs[0]);
      else if (n.op == "call" && n.data.size() == 1 && n.data[0].denominator() == 1 && n.data[0] >= 0 &&
               n.data[0] < Q(checker.specs.size())) {
        const Id sid = n.data[0].numerator().convert_to<Id>();
        if (xs.size() + 1 == checker.specs[sid].slots) out = checker.call(sid, xs);
      } else if (auto hit = arena.find_node(n.op, xs, n.data, n.tag)) out = *hit;
      memo.emplace(id, out);
      return out;
    };
    const Id result = visit(root, 0);
    if (result != invalid) ++arena.stats["max_reduction_tree_point_instantiations"];
    return result;
  }
  std::shared_ptr<const std::set<Id>> enumerate(Id call) {
    if (auto it = instances.find(call); it != instances.end()) return it->second;
    const auto &n = arena.nodes[call];
    const Id sid = n.data[0].numerator().convert_to<Id>();
    const Spec &s = checker.specs[sid];
    if (s.count > Z(sentryward::work_bounds::RouteBound<size_t>(size_t(1) << 15))) { sentryward::work_bounds::Hit(); return nullptr; }
    auto out = std::make_shared<std::set<Id>>();
    const Id pattern = s.pattern;
    const size_t slots = s.slots, axis = s.axis;
    const Z count = s.count;
    const std::vector<Id> params = n.args;
    for (Z k = 0; k < count; ++k) {
      charge(8);
      std::vector<Id> cap(slots);
      size_t next = 0;
      for (size_t i = 0; i < slots; ++i) cap[i] = i == axis ? arena.constant(Q(k)) : params[next++];
      Id body = checker.instantiate_body(pattern, cap);
      if (body == invalid) body = instantiate_at_point(pattern, cap);
      if (body == invalid) return nullptr;  // an element the Arena does not hold: not cached (it may appear)
      body = orient(checker.canonicalize(body));
      if (!arena.nodes[body].facts.finite) {
        // Masked instances (rule masked_leaf): the extended scope only; an instance that is -inf is no element.
        const Id masked = base_scope ? invalid : masked_leaf(body);
        if (masked == invalid) return nullptr;
        if (!arena.neginf(masked)) out->insert(orient(masked));
        continue;
      }
      out->insert(body);
    }
    std::shared_ptr<const std::set<Id>> result(std::move(out));
    instances.emplace(call, result);
    return result;
  }
  // Rule (cases on an output coordinate of the tree): a kernel's tree for one output family may name output
  // coordinates that its reduction does not depend on (the lane that holds an element depends on the output
  // point the family template stands for: leaves c + 4 * o for an output coordinate o). The coordinates that
  // occur in the leaves but in no instance are fixed to each value of their (finite, integer) domains in turn;
  // at every point the leaves, rebuilt with the values (restrict_axis: points of the declared domains), must be
  // exactly the instances. Then the tree is the Call at every point, hence everywhere. At most 256 points.
  // O(points x leaves x leaf size).
  // The leaves at every point of the split coordinates: the output coordinates that occur in the leaves but not
  // in the Call's arguments (its instances depend only on those). Empty when there is no such coordinate or
  // more than 256 points, or a leaf is not finite at a point. Rebuilding the leaves first also creates the
  // elements the instances read. O(points x leaves x leaf size).
  std::optional<std::vector<std::set<Id>>> point_leaves(Id call, const Shell &leaves) {
    std::set<Id> call_free;
    for (Id arg : arena.nodes[call].args) call_free.insert(arena.nodes[arg].free.begin(), arena.nodes[arg].free.end());
    std::vector<Id> split;
    for (Id term : leaves.terms)
      for (Id v : arena.nodes[term].free)
        if (!call_free.contains(v) && arena.nodes[v].op == "var" && arena.nodes[v].tag.starts_with("output:") &&
            std::find(split.begin(), split.end(), v) == split.end()) split.push_back(v);
    if (split.empty()) return {};
    Z points = 1;
    for (Id v : split) {
      const auto &b = arena.nodes[v].bounds;
      if (!b || b->first.denominator() != 1 || b->second.denominator() != 1 || b->second < b->first) return {};
      points *= (b->second - b->first).numerator() + 1;
      if (points > 256) return {};
    }
    std::vector<std::set<Id>> out;
    std::vector<Z> at(split.size());
    for (size_t i = 0; i < split.size(); ++i) at[i] = arena.nodes[split[i]].bounds->first.numerator();
    while (true) {
      std::set<Id> fixed;
      for (Id term : leaves.terms) {
        charge(4);
        Id x = term;
        for (size_t i = 0; i < split.size(); ++i) x = checker.restrict_axis(x, split[i], arena.constant(Q(at[i])));
        x = orient(checker.canonicalize(x));
        if (!arena.nodes[x].facts.finite) return {};
        fixed.insert(x);
      }
      out.push_back(std::move(fixed));
      size_t i = 0;
      for (; i < split.size(); ++i) {
        if (Q(++at[i]) <= arena.nodes[split[i]].bounds->second) break;
        at[i] = arena.nodes[split[i]].bounds->first.numerator();
      }
      if (i == split.size()) return out;
    }
  }
  Id prove(Id call, Id tree) {
    const auto key = std::pair(call, tree);
    if (auto it = proofs.find(key); it != proofs.end()) return it->second;
    Id result = invalid;
    if (const auto leaves = shell(tree)) {
      auto elements = enumerate(call);
      bool covered = elements && !elements->empty();
      if (covered) for (Id element : *elements) if (!leaves->terms.contains(element)) { covered = false; break; }
      // The leaves with their selection chains split, when the leaves as they are do not cover the instances.
      const std::set<Id> *terms = &leaves->terms;
      if (!base_scope && !covered && elements && !elements->empty() && leaves->split != leaves->terms) {
        covered = std::all_of(elements->begin(), elements->end(), [&](Id e) { return leaves->split.contains(e); });
        if (covered) { terms = &leaves->split; ++arena.stats["max_reduction_split_chain_trees"]; }
      }
      std::optional<std::vector<std::set<Id>>> points;
      if (!covered && (points = point_leaves(call, *leaves)) && !elements) elements = enumerate(call);
      bool every_point = points && elements && !elements->empty();
      if (every_point) for (const auto &fixed : *points) if (fixed != *elements) { every_point = false; break; }
      if (elements) {
        if (!covered && every_point) {
          // Equal to the Call at every point of the split coordinates (no other leaves there).
          std::vector<Id> operands{call};
          operands.insert(operands.end(), leaves->constants.begin(), leaves->constants.end());
          result = arena.maximum(std::move(operands));
          instance_count += elements->size();
          leaf_count += leaves->terms.size() + leaves->unrolled;
          masked_count += leaves->masked;
          ++arena.stats["max_reduction_tree_point_cases"];
        } else if (covered) {
          std::vector<Id> operands{call};
          for (Id term : *terms) if (!elements->contains(term)) operands.push_back(term);
          operands.insert(operands.end(), leaves->constants.begin(), leaves->constants.end());
          result = arena.maximum(std::move(operands));
          instance_count += elements->size();
          leaf_count += leaves->terms.size() + leaves->unrolled;
          masked_count += leaves->masked;
        }
      }
    }
    proofs.emplace(key, result);
    return result;
  }
  // optimized with each replaced tree substituted; other nodes rebuilt by their constructors (Checker::reapply).
  // Folds are kept as they are (a binder-dependent tree inside a Fold body is not a target), unless fold_bodies is
  // set: then a Fold is rebuilt from its substituted operands (Checker::reapply, its canonical constructor), and
  // rewrite() keeps only replacements whose tree names no variable that is not free in the whole value (no Fold
  // binder), so a tree inside a Fold body is replaced only where it does not depend on the binder: T = C holds as an
  // identity in the free variables, hence in the body at every value of the binder. O(nodes).
  // fold_bodies: keep only the replacements of nodes whose variables are all free in `root` (no Fold binder; the
  // free lists are sorted). O(replacements x their free variables x log).
  void binder_free(std::unordered_map<Id, Id> &replace, Id root) const {
    const auto &outer = arena.nodes[root].free;
    std::erase_if(replace, [&](const auto &entry) {
      for (Id v : arena.nodes[entry.first].free) if (!std::binary_search(outer.begin(), outer.end(), v)) return true;
      return false;
    });
  }
  Id substitute(Id root, const std::unordered_map<Id, Id> &replace) {
    using Step = Checker::RebuildStep;
    return checker.rebuild_bottom_up(root, [&] { charge(); return true; }, [&](Id id) {
      if (auto it = replace.find(id); it != replace.end()) return Step::to(it->second);
      const auto &n = arena.nodes[id];
      if (n.args.empty() || (n.op == "fold" && !fold_bodies)) return Step::to(id);
      return Step{};
    });
  }

  // Rule (value at its own argmax). Let
  // F = first_argmax(v_0..v_{n-1}; d_0 < ... < d_{n-1}) (its values finite) and X a max (or masked_max) whose leaves
  // are exactly {v_j}. The maximum of finitely many finite values is attained, and F is the index d_j* of the least j*
  // attaining it, so X = v_j*. If one template T(z) of an integer index z gives T(d_j) = v_j for every j, then
  // X = v_j* = T(d_j*) = T(F). The template is proposed by anti-unification of the first two leaves (template_of)
  // and then checked at every index d_j: T restricted to z = d_j (Checker::restrict_axis, constructors of the
  // canonical forms) must be the leaf v_j itself after canonicalization. A leaf that differs declines the rule. The
  // instantiation T(F) is the same substitution with z = F. Every constructor rule used while building T(z) holds for
  // every integer z in [d_0, d_{n-1}] (z's declared domain), so also at F. A masked tournament round (leaves
  // select(G == d_j, c, u_j)) gives T(F) = select(G == F, c, u(F)): the mask stays, so the value is exact also
  // where F may equal G. +0 = -0 is not used (no value is compared). O(n x leaf size) per (X, F), cached.
  //
  // The anti-unification of two canonical nodes at indices d0 != d1: equal nodes are shared; two constants c0, c1
  // give c0 + (c1 - c0) (z - d0) / (d1 - d0); nodes with the same operation, tag, data and arity are matched
  // argument by argument (commutative sums, products and maxima also with the equal operands paired first) and
  // rebuilt (Checker::reapply). Only a proposal: the check above decides. At most 4096 visited pairs.
  Id anti_unify(Id A, Id B, Id z, const Q &d0, const Q &d1, std::map<std::pair<Id, Id>, Id> &memo) {
    charge();
    if (A == B) return A;
    if (auto it = memo.find({A, B}); it != memo.end()) return it->second;
    if (memo.size() > 4096) return invalid;
    memo[{A, B}] = invalid;
    Id result = invalid;
    const auto ca = arena.value(A), cb = arena.value(B);
    if (ca && cb) {
      const Q slope = (*cb - *ca) / (d1 - d0);
      result = arena.add({A, arena.mul({arena.constant(slope), arena.sub(z, arena.constant(d0))})});
    } else if (!ca && !cb) {
      const auto &na = arena.nodes[A], &nb = arena.nodes[B];
      if (na.op == nb.op && na.tag == nb.tag && na.data == nb.data && na.args.size() == nb.args.size() &&
          !na.args.empty() && na.op != "fold" && na.op != "var" && na.op != "first_argmax") {
        const auto args_a = na.args, args_b = nb.args;
        std::vector<Id> children;
        bool ok = true;
        for (size_t i = 0; i < args_a.size() && ok; ++i) {
          children.push_back(anti_unify(args_a[i], args_b[i], z, d0, d1, memo));
          ok = children.back() != invalid;
        }
        const std::string op = na.op;
        if (!ok && (op == "max" || op == "masked_max" || op == "mul")) {
          // Sorted operands may sit at other positions: pair the equal ones, then the rest in order.
          std::vector<Id> rest_a, rest_b;
          std::set<Id> in_b(args_b.begin(), args_b.end()), in_a(args_a.begin(), args_a.end());
          children.clear();
          for (Id x : args_a) if (in_b.contains(x)) children.push_back(x); else rest_a.push_back(x);
          for (Id y : args_b) if (!in_a.contains(y)) rest_b.push_back(y);
          ok = rest_a.size() == rest_b.size() && (op != "masked_max");
          for (size_t i = 0; i < rest_a.size() && ok; ++i) {
            children.push_back(anti_unify(rest_a[i], rest_b[i], z, d0, d1, memo));
            ok = children.back() != invalid;
          }
        }
        if (ok) result = children == args_a ? A : checker.reapply(A, children);
      }
    }
    memo[{A, B}] = result;
    return result;
  }
  // The value of max X at the first argmax F (rule above), or invalid. Cached per (X, F).
  Id value_at_argmax(Id X, Id F) {
    const auto key = std::pair(X, F);
    if (auto it = argmax_value_cache.find(key); it != argmax_value_cache.end()) return it->second;
    Id result = invalid;
    const auto values = arena.nodes[F].args;
    const auto indices = arena.nodes[F].data;
    bool finite = values.size() >= 2 && values.size() == indices.size();
    for (Id v : values) finite = finite && arena.nodes[v].facts.finite;
    for (const Q &d : indices) finite = finite && d.denominator() == 1;
    if (finite) {
      const Id z = arena.var("argmax-template:" + std::to_string(F), indices.front(), indices.back());
      std::map<std::pair<Id, Id>, Id> memo;
      Id T = anti_unify(values[0], values[1], z, indices[0], indices[1], memo);
      for (size_t j = 0; T != invalid && j < values.size(); ++j) {
        charge(4);
        if (checker.canonicalize(checker.restrict_axis(T, z, arena.constant(indices[j]))) != checker.canonicalize(values[j]))
          T = invalid;
      }
      if (T != invalid) {
        result = checker.canonicalize(checker.restrict_axis(T, z, F));
        ++arena.stats["max_value_at_argmax_templates"];
      } else ++arena.stats["max_value_at_argmax_declines"];
    }
    argmax_value_cache.emplace(key, result);
    return result;
  }
  // Every max / masked_max shell of `root` whose leaves are exactly the values of a first_argmax node of either side
  // replaced by its value at that argmax (value_at_argmax). Only when the Arena holds a first_argmax node. O(nodes).
  Id argmax_value_rewrite(Id reference, Id root) {
    if (!arena.stats.contains("first_argmax_nodes")) return root;
    std::map<std::set<Id>, Id> argmaxes;
    {
      std::vector<Id> todo{reference, root};
      std::unordered_set<Id> seen;
      while (!todo.empty()) {
        charge();
        const Id x = todo.back(); todo.pop_back();
        if (!seen.insert(x).second) continue;
        const auto &n = arena.nodes[x];
        if (n.op == "first_argmax") argmaxes.emplace(std::set<Id>(n.args.begin(), n.args.end()), x);
        if (n.op == "fold") continue;
        todo.insert(todo.end(), n.args.begin(), n.args.end());
      }
    }
    if (argmaxes.empty()) return root;
    std::unordered_map<Id, Id> replace;
    std::vector<Id> todo{root};
    std::unordered_set<Id> seen;
    while (!todo.empty()) {
      charge();
      const Id x = todo.back(); todo.pop_back();
      if (!seen.insert(x).second) continue;
      const auto &n = arena.nodes[x];
      if (n.op == "fold") continue;
      if (n.op == "max" || n.op == "masked_max") {
        const std::set<Id> leaves = arena.max_leaves(x);
        charge(leaves.size());
        if (auto it = argmaxes.find(leaves); it != argmaxes.end())
          if (const Id v = value_at_argmax(x, it->second); v != invalid) { replace.emplace(x, v); continue; }
        todo.insert(todo.end(), leaves.begin(), leaves.end());
        continue;
      }
      todo.insert(todo.end(), n.args.begin(), n.args.end());
    }
    if (replace.empty()) return root;
    argmax_values += replace.size();
    arena.stats["max_value_at_argmax_replacements"] += replace.size();
    return substitute(root, replace);
  }
  // Rule (an instance of a Max reduction is at most the reduction). A target C = max_k B(k)
  // is at least each of its instances. For t = k * y * recip(D) with D = C or D = max(constants, C), or s times
  // either with a constant s > 0 (extended scope: t = (k / s) * y * recip(D / s)), and D > 0 (a
  // positive constant operand, or C proved positive): if |y| is an instance of C then 0 <= |y| <= C <= D, so
  // |y / D| <= 1 and t lies in [-|k|, |k|]; if y itself is an instance and y >= 0 then y / D lies in [0, 1]. A clamp
  // clamp(t, lo, hi) whose interval contains that range is t itself (the quantizer's saturation to +-448 of
  // 448 * o / max(eps, amax) with o an element of amax). Instances are the canonical enumeration of C (enumerate),
  // compared as nodes. Exact. O(factors + instances), cached per clamp node.
  bool inactive_clamp(Id c) {
    if (auto it = clamp_cache.find(c); it != clamp_cache.end()) return it->second;
    bool result = false;
    const auto &n = arena.nodes[c];
    const auto &t = arena.nodes[n.args[0]];
    const Q lo = n.data[0], hi = n.data[1];
    if (t.op == "mul" && t.data.size() == 1 && t.args.size() >= 2) {
      Q k = t.data[0];
      // The divisor D of t: the argument of a reciprocal factor that is C, max(constants, C), or a positive
      // constant multiple s * X of either (one factor X; then t = (k / s) * y / X, the same value). Other
      // reciprocal factors (a sigmoid's 1 / (1 + exp(-x)) of the element) belong to y.
      const auto divisor = [&](Id D, Id &call, bool &positive, Q &scale) {
        call = invalid; positive = false; scale = 1;
        if (const auto &m = arena.nodes[D]; m.op == "mul" && m.data.size() == 1 && m.args.size() == 1 && m.data[0] > 0) {
          scale = m.data[0];
          D = m.args[0];
        }
        const auto &dn = arena.nodes[D];
        // A Max reduction Call (target(): intrinsic to the node, so the cached result holds in every family).
        if (target(D)) call = D;
        else if (dn.op == "max")
          for (Id x : dn.args) {
            if (const auto v = arena.value(x)) { positive = positive || *v > 0; continue; }
            if (call != invalid || !target(x)) { call = invalid; positive = false; break; }
            call = x;
          }
        if (call == invalid) return false;
        positive = positive || arena.nodes[call].facts.pos;
        return true;
      };
      Id reciprocal = invalid, call = invalid;
      bool positive = false;
      std::vector<Id> rest;
      bool ok = false;
      if (base_scope) {
        // The base scope: the first reciprocal factor is the divisor, D = C or max(constants, C) with C
        // one of the rewrite's targets (base_targets).
        for (Id f : t.args) {
          if (arena.nodes[f].op == "recip" && arena.nodes[f].args.size() == 1 && reciprocal == invalid) reciprocal = f;
          else rest.push_back(f);
        }
        ok = reciprocal != invalid && !rest.empty();
        if (ok) {
          const auto listed = [&](Id x) {
            return std::find(base_targets.begin(), base_targets.end(), x) != base_targets.end();
          };
          const Id D = arena.nodes[reciprocal].args[0];
          const auto &dn = arena.nodes[D];
          if (listed(D)) call = D;
          else if (dn.op == "max")
            for (Id x : dn.args) {
              if (const auto v = arena.value(x)) { positive = positive || *v > 0; continue; }
              if (call != invalid || !listed(x)) { call = invalid; positive = false; break; }
              call = x;
            }
          ok = call != invalid;
          positive = positive || (ok && arena.nodes[call].facts.pos);
        }
      } else {
        for (Id f : t.args) {
          Id found = invalid; bool pos = false; Q scale = 1;
          if (reciprocal == invalid && arena.nodes[f].op == "recip" && arena.nodes[f].args.size() == 1 &&
              divisor(arena.nodes[f].args[0], found, pos, scale)) {
            reciprocal = f; call = found; positive = pos; k /= scale;
          } else rest.push_back(f);
        }
        ok = reciprocal != invalid && !rest.empty();
      }
      if (ok && positive) {
        if (const auto elements = enumerate(call)) {
          Id y = rest.size() == 1 ? rest[0] : arena.mul(rest);
          // A constant common to y's terms belongs to the scale: y = s * y0 with s the magnitude of the first
          // coefficient of a sum (or a product's coefficient), so t = (k s) y0 / D. Exact (the same value).
          Q scale = 1;
          if (const auto &yn = arena.nodes[y]; yn.op == "add" && yn.args.size() == yn.data.size() && !yn.data.empty() &&
              yn.data[0] != 0 && yn.data[0] != 1 && yn.data[0] != -1)
            scale = yn.data[0] < 0 ? Q(-yn.data[0]) : yn.data[0];
          else if (yn.op == "mul" && yn.data.size() == 1 && yn.data[0] != 0 && yn.data[0] != 1 && yn.data[0] != -1)
            scale = yn.data[0] < 0 ? Q(-yn.data[0]) : yn.data[0];
          if (scale != 1) y = arena.mul({arena.constant(1 / scale), y});
          const Q kk = k * scale, m = kk < 0 ? Q(-kk) : kk;
          Q low = 0, high = 0;
          bool bounded = false;
          if (an_instance(arena.absolute(y), call, *elements)) { low = -m; high = m; bounded = true; }
          else if (arena.nodes[y].facts.nn && arena.nodes[y].facts.finite && an_instance(y, call, *elements)) {
            low = std::min(Q(0), kk); high = std::max(Q(0), kk); bounded = true;
          }
          result = bounded && lo <= low && high <= hi;
        }
      }
    }
    clamp_cache.emplace(c, result);
    return result;
  }
  // Whether `value` is an instance of `call` (one of its enumerated canonical instances `elements`) for every value
  // of the output coordinates it names that the Call's arguments do not (the element an output point reads: the
  // instances depend only on the Call's arguments). Those coordinates are fixed to each value of their finite
  // integer domains in turn (Checker::restrict_axis, points of the declared domains); at most 256 points.
  // O(points x value size).
  bool an_instance(Id value, Id call, const std::set<Id> &elements) {
    const Id canonical = checker.canonicalize(value);
    if (elements.contains(orient(canonical))) return true;
    std::set<Id> call_free;
    for (Id arg : arena.nodes[call].args) call_free.insert(arena.nodes[arg].free.begin(), arena.nodes[arg].free.end());
    std::vector<Id> split;
    for (Id v : arena.nodes[canonical].free)
      if (!call_free.contains(v) && arena.nodes[v].op == "var" && arena.nodes[v].tag.starts_with("output:")) split.push_back(v);
    if (split.empty()) return false;
    Z points = 1;
    for (Id v : split) {
      const auto &b = arena.nodes[v].bounds;
      if (!b || b->first.denominator() != 1 || b->second.denominator() != 1 || b->second < b->first) return false;
      points *= (b->second - b->first).numerator() + 1;
      if (points > 256) return false;
    }
    std::vector<Z> at(split.size());
    for (size_t i = 0; i < split.size(); ++i) at[i] = arena.nodes[split[i]].bounds->first.numerator();
    while (true) {
      charge(4);
      Id x = canonical;
      for (size_t i = 0; i < split.size(); ++i) x = checker.restrict_axis(x, split[i], arena.constant(Q(at[i])));
      if (!elements.contains(orient(checker.canonicalize(x)))) return false;
      size_t i = 0;
      for (; i < split.size(); ++i) {
        if (Q(++at[i]) <= arena.nodes[split[i]].bounds->second) break;
        at[i] = arena.nodes[split[i]].bounds->first.numerator();
      }
      if (i == split.size()) return true;
    }
  }
  Id inactive_clamp_rewrite(Id root, const std::vector<Id> &targets) {
    std::unordered_map<Id, Id> replace;
    std::vector<Id> todo{root};
    std::unordered_set<Id> seen;
    // Barren subgraphs (rule above): keyed by the target list (the base scope's divisors are its targets).
    WalkMemo &barren = clamp_walks[targets];
    WalkRecord record;
    while (!todo.empty()) {
      charge();
      const Id x = todo.back(); todo.pop_back();
      if (!seen.insert(x).second) continue;
      if (barren.contains(x)) { ++arena.stats["max_reduction_walk_barren_skips"]; continue; }
      const auto &n = arena.nodes[x];
      record.begin(x, false);
      if (n.op == "fold") continue;
      if (n.op == "clamp" && n.args.size() == 1 && n.data.size() == 2 && inactive_clamp(x)) {
        replace.emplace(x, n.args[0]);
        todo.push_back(n.args[0]);
        record.visits[x].replaced = true;
        continue;
      }
      todo.insert(todo.end(), n.args.begin(), n.args.end());
      record.push(x, n.args.data(), n.args.data() + n.args.size());
    }
    mark_barren(record, barren);
    if (fold_bodies) binder_free(replace, root);
    if (replace.empty()) return root;
    inactive_clamps += replace.size();
    arena.stats["max_reduction_inactive_clamps"] += replace.size();
    return substitute(root, replace);
  }

public:
  J last_receipt = J::object();
  std::string last_failure;
  // Whether the rewrite also replaces trees inside Fold bodies that do not depend on the Fold's binder (see
  // substitute). Off by default; set only by the max-tree route's cases on a split coordinate (comparison.cpp).
  bool fold_bodies = false;
  explicit MaxReductionTree(Checker &owner, bool base = false)
      : checker(owner), arena(owner.arena), limit(sentryward::work_bounds::RouteBound<size_t>(size_t(1) << 24)),
        base_scope(base) {}

  // The optimized value with every max tree proved equal to a Max reduction Call of the reference replaced by
  // that Call (and its remaining operands); the optimized value itself when nothing was replaced. Each
  // replacement is an exact equality, so the result equals `optimized`; the caller compares it with the
  // reference as usual.
  std::optional<Id> rewrite(Id reference, Id kernel) {
    work = 0; replaced = instance_count = leaf_count = argmax_values = inactive_clamps = masked_count = 0;
    last_failure.clear(); last_receipt = J::object();
    Id result = kernel;
    try {
      // Only a comparison whose reference registered a Max reduction has a target (O(active specs)).
      std::vector<Id> targets;
      if (std::any_of(checker.active_specs.begin(), checker.active_specs.end(), [&](Id sid) {
            return sid < checker.specs.size() && checker.specs[sid].maximum; })) {
        std::vector<Id> todo{reference};
        std::unordered_set<Id> seen;
        while (!todo.empty()) {
          charge();
          const Id x = todo.back(); todo.pop_back();
          if (!seen.insert(x).second) continue;
          // Every Max Call of the reference is a target (with only the first 16, a value with more reductions, one
          // per row of a select chain, would leave the later rows' trees and clamps undecided). Pair proofs and
          // enumerations are cached; the work bound covers them.
          // Base scope: the first 16 in discovery order.
          if (target(x)) { if (!base_scope || targets.size() < 16) targets.push_back(x); continue; }
          const auto &n = arena.nodes[x];
          todo.insert(todo.end(), n.args.begin(), n.args.end());
        }
      }
      if (!base_scope) std::sort(targets.begin(), targets.end());
      else base_targets = targets;
      if (targets.empty()) last_failure = "no_max_reduction_call";
      else {
        std::unordered_map<Id, Id> replace;
        std::vector<Id> todo{kernel};
        std::unordered_set<Id> seen;
        size_t trees = 0;
        WalkMemo &barren = tree_walks[targets];
        WalkRecord record;
        while (!todo.empty()) {
          charge();
          const Id x = todo.back(); todo.pop_back();
          if (!seen.insert(x).second) continue;
          if (auto it = barren.find(x); it != barren.end()) { trees += it->second; ++arena.stats["max_reduction_walk_barren_skips"]; continue; }
          const auto &n = arena.nodes[x];
          record.begin(x, max_shell(x));
          if (max_shell(x)) {
            ++trees;
            Id found = invalid;
            for (Id call : targets) if ((found = prove(call, x)) != invalid) break;
            if (found != invalid && found != x) { replace.emplace(x, found); record.visits[x].replaced = true; continue; }
            // A tree that is no reduction: look for others below its non-max leaves only.
            if (const auto leaves = shell(x)) {
              for (Id term : leaves->descend) todo.push_back(term);
              record.push(x, leaves->descend.data(), leaves->descend.data() + leaves->descend.size());
              continue;
            }
          }
          todo.insert(todo.end(), n.args.begin(), n.args.end());
          record.push(x, n.args.data(), n.args.data() + n.args.size());
        }
        mark_barren(record, barren);
        if (fold_bodies) binder_free(replace, kernel);
        if (replace.empty()) last_failure = trees ? "no_tree_covers_a_reduction" : "no_max_tree";
        else {
          replaced = replace.size();
          result = substitute(kernel, replace);
          arena.stats["max_reduction_tree_replacements"] += replaced;
        }
        // Rule (an instance is at most its Max reduction): inactive clamps of the (rewritten) value.
        result = inactive_clamp_rewrite(result, targets);
      }
    } catch (const Miss &miss) {
      last_failure = miss.why;
      ++arena.stats["max_reduction_tree_budget_declines"];
      return kernel;
    }
    // Rule (value at its own argmax): with or without a Max reduction Call. Its own work budget: a refusal keeps the
    // rewrites above.
    try {
      work = 0;
      result = argmax_value_rewrite(reference, result);
    } catch (const Miss &) {
      ++arena.stats["max_value_at_argmax_budget_declines"];
    }
    if (result == kernel) return kernel;
    last_receipt = {{"method", "max_tree_as_max_reduction"},
                    {"replaced_trees", replaced},
                    {"reference_instances", instance_count},
                    {"tree_leaves", leaf_count},
                    {"semantics", "real maximum: +0 = -0; every leaf and instance proved finite (no NaN)"}};
    if (inactive_clamps) last_receipt["inactive_clamps"] = inactive_clamps;
    if (masked_count) {
      // Rule masked_leaf: the receipt states the extended-real reading of the masked leaves.
      last_receipt["masked_leaves"] = masked_count;
      last_receipt["semantics"] = "real maximum: +0 = -0; every leaf and instance proved finite (no NaN) or "
                                  "-inf where its mask holds (the identity of max)";
    }
    if (argmax_values) last_receipt["values_at_argmax"] = argmax_values;
    return result;
  }
};

} // namespace rg
