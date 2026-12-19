#pragma once
#include "checker.hpp"

namespace rg {
// Select(c, A, B) whose arms agree wherever c holds is B. The condition c recognized here says that a
// nonnegative weighted sum of Boolean products is zero (a warp ballot of a per-lane predicate,
// masked and compared with zero), so every product is zero and in each one some factor is false.
// A product [M <= m]·[M' != m] whose M and M' are maxima over the same operand multiset X gives
// max(X) >= m: either max(X) = m, or not max(X) <= m. Under these facts a maximum over X and m is
// the maximum over X. A and B are rewritten under the facts, every maximum by its flattened operand
// multiset; when the rewrites are the same node, A = B wherever c holds, so the Select is B for
// every input. Exact. Cost: each stored node is visited once per comparison (memoized across
// families), plus one bounded rewrite of A and B per Select with such a condition.
//
// Rule (arms equal under an equality, `equality_arms`): Select(x == y, A, B)
// with x and y finite whose arms become the same node when every occurrence of y is replaced by x
// (Checker::substitute_nodes, the exact constructors) is B; Select(x != y, A, B) likewise is A. Where
// x = y the replaced terms have equal values, so A = A[y:=x] = B[y:=x] = B there, and elsewhere the
// Select takes B (resp. A): the same value for every input. Finiteness of x and y is required (with
// x = y = -inf, c x - c y is NaN, not 0). An online-softmax row-sum correction,
// select(m_old == m_new, 1/2, exp2(c (m_old - m_new)) / 2), is
// then exp2(c (m_old - m_new)) / 2, the same exponential as its accumulator's
// select(m_old == m_new, 1, exp2(c (m_old - m_new))). Used only in an instance of its own (the
// conditional-select route's second candidate, after the base elimination declines). Cost: two
// substitutions over the arms (substitute_nodes, at most 4096 nodes, else no rewrite) per Select with an
// equality condition of finite operands, once per node per comparison (memoized like the base rule).
//
// Same rule, constant direction: when that substitution does not make the arms
// the same node and one operand of the equality is a nonzero constant k (the other, x, not a constant),
// every occurrence of x is replaced by k instead. Where x == k holds, x has the finite nonzero value k, so
// A = A[x:=k] and B = B[x:=k] there (the exact constructors fold k as the value x has); elsewhere the
// Select takes B (resp. A). x itself need not be proved finite: the condition fixes its value. Zero is
// excluded because x == 0 also holds for x = -0, which the constant 0 does not distinguish. An integer-valued x
// (Arena::known_bits: an index or a flag; selects on those are the coordinate case splits' business) is skipped, a
// cost choice only (fewer rewrites, never a different value). An
// epilogue select(recip(l) == 1, acc, recip(l) acc) is then recip(l) acc. Cost: one more substitution over both
// arms (shared memo, outside Fold bodies, charged to the elimination's work budget) per such Select, after the
// first ones failed; memoized like the base rule.
//
// Same rule, Boolean disjunction: Select(c, A, B) whose condition c is a disjunction of
// Boolean literals (a literal, a max of disjunctions, a Max Fold whose initial value and body are disjunctions,
// or 1 - P with P a product of Booleans, the conjunction of their complements; a warp vote.any of x_l != k over
// the lanes is the Max Fold of the own lane's literal and the other lanes', or, unrolled, 1 - prod_l [x_l == k])
// takes the values 0 and 1 only. Where c = 0 every literal of the disjunction is 0 and every factor of such a
// conjunction is 1; for each literal outside a Fold body that then says x == k (x != k false, x == k true, or
// their complements), with k a nonzero constant, x has the value k. When
// A[x:=k] and B[x:=k] (all such x at once, the exact constructors) are the same node, A = B wherever c = 0,
// and the Select is A for every input. A correction warp that rescales its accumulator only when some
// lane's factor differs from 1, select(any_l(f_l != 1), f acc, acc), is f acc. Cost: one bounded
// walk of c (at most 64 nodes) and one substitution over both arms per such Select, after the forms above failed.
class ConditionalSelect {
  Checker &checker;
  Arena &arena;
  // Bounds on the shapes and the work of one elimination.
  static constexpr size_t max_products = 64, max_leaves = 4096, max_rewrite_nodes = 200000;
  // The substitution of the constant-direction and disjunction forms: at most this many distinct nodes over both arms
  // of one Select, else no rewrite, as Checker::substitute_nodes (which the equality form uses).
  static constexpr size_t max_substituted_nodes = 4096;
  struct Fact {
    std::vector<Id> operands;  // sorted maximum operands X
    Id floor = invalid;        // m, with max(X) >= m
  };
  std::unordered_map<Id, std::optional<std::vector<Id>>> leaf_cache;
  // Elimination results, shared by every family of one comparison: a node's result depends only on
  // the node, so each stored node is visited once per comparison, not once per family.
  std::unordered_map<Id, Id> eliminated;
  size_t work = 0;

  // The sorted operand multiset of a maximum, nested maxima flattened.
  std::optional<std::vector<Id>> leaves(Id root) {
    if (auto it = leaf_cache.find(root); it != leaf_cache.end()) return it->second;
    std::vector<Id> out, todo{root};
    while (!todo.empty()) {
      Id id = todo.back(); todo.pop_back();
      if (arena.nodes[id].op == "max") for (Id x : arena.nodes[id].args) todo.push_back(x);
      else out.push_back(id);
      if (out.size() + todo.size() > sentryward::work_bounds::RouteBound(max_leaves)) { sentryward::work_bounds::Hit(); return leaf_cache[root] = std::nullopt; }
    }
    std::sort(out.begin(), out.end());
    return leaf_cache[root] = out;
  }
  // A Boolean as one comparison and its polarity: compare(op, X, k) itself, select(compare, 1, 0)
  // likewise, select(compare, 0, 1) as its complement, and 1 - b as the complement of b.
  struct Literal { Id compare = invalid; bool positive = true; };
  std::optional<Literal> literal(Id x) const {
    const auto &n = arena.nodes[x];
    if (n.op == "compare" && n.args.size() == 2) return Literal{x, true};
    if (n.op == "select" && n.args.size() == 3 && arena.nodes[n.args[0]].op == "compare") {
      if (n.args[1] == arena.zero && n.args[2] == arena.one) return Literal{n.args[0], false};
      if (n.args[1] == arena.one && n.args[2] == arena.zero) return Literal{n.args[0], true};
    }
    const auto t = const_cast<Arena &>(arena).terms(x);
    if (t.size() == 2)
      for (unsigned j = 0; j < 2; ++j)
        if (t[j].first == arena.one && t[j].second == 1 && t[1-j].second == -1) {
          auto inner = literal(t[1-j].first);
          if (inner) { inner->positive = !inner->positive; return inner; }
        }
    return {};
  }
  // Rule (Boolean disjunction, see the header): whether c is a disjunction of literals; with `collect`, the
  // literals x != k (k a nonzero constant, x not a constant) outside Fold bodies are added to `out` as x -> k
  // (false when one x would get two constants). At most 64 nodes are visited, else false.
  bool disjunction_literals(Id c, bool collect, std::unordered_map<Id, Id> &out, size_t &visited, bool value = false) {
    // `value`: the Boolean value c has wherever the Select's condition is 0 (false for the condition itself and
    // for every operand of a disjunction, true for every factor of the conjunction P in 1 - P).
    if (++visited > 64) return false;
    if (auto l = literal(c)) {
      const Node cmp = arena.nodes[l->compare];
      // x == k follows from the literal's value: [x != k] = 0, [x == k] = 1, or their complements.
      const bool equal = (cmp.tag == "ne" && l->positive != value) || (cmp.tag == "eq" && l->positive == value);
      if (collect && equal && cmp.args.size() == 2 && cmp.data.empty())
        for (unsigned side = 0; side < 2; ++side) {
          const Id k = cmp.args[side], x = cmp.args[1 - side];
          const auto kv = arena.value(k);
          if (!kv || *kv == 0 || arena.value(x) || arena.known_bits(x).integer) continue;
          if (auto [it, inserted] = out.emplace(x, k); !inserted && it->second != k) return false;
          break;
        }
      return true;
    }
    const Node n = arena.nodes[c];
    if (!value && n.op == "max" && !n.args.empty()) {
      for (Id x : n.args) if (!disjunction_literals(x, collect, out, visited, false)) return false;
      return true;
    }
    if (!value && n.op == "fold" && n.tag == "Max" && n.args.size() == 2)
      return disjunction_literals(n.args[0], collect, out, visited, false) &&
             disjunction_literals(n.args[1], false, out, visited, false);
    // A conjunction of Booleans (a product with coefficient 1) whose value is 1: every factor is 1.
    if (value && n.op == "mul" && n.data.size() == 1 && n.data[0] == 1 && !n.args.empty()) {
      for (Id x : n.args) if (!disjunction_literals(x, collect, out, visited, true)) return false;
      return true;
    }
    // 1 - P (a vote.any unrolled over the lanes: 1 - prod_l (1 - [p_l])) is 0 exactly where P = 1.
    if (!value) {
      const auto t = arena.terms(c);
      if (t.size() == 2)
        for (unsigned j = 0; j < 2; ++j)
          if (t[j].first == arena.one && t[j].second == 1 && t[1 - j].second == -1)
            return disjunction_literals(t[1 - j].first, collect, out, visited, true);
    }
    return false;
  }
  // Rule (constant direction and Boolean disjunction): x with each node of `replace`
  // substituted everywhere outside Fold bodies, parents rebuilt by their constructors, with the constant folds of
  // Checker::substitute_nodes (a word of a constant, 2^k of an integer |k| <= 64) and its limit of 4096 distinct
  // nodes (else invalid: no rewrite). `memo` is shared by both arms of one Select. Exact (substitution).
  Id substitute(Id x, const std::unordered_map<Id, Id> &replace, std::unordered_map<Id, Id> &memo) {
    std::vector<std::pair<Id, bool>> todo{{x, false}};
    while (!todo.empty()) {
      arena.check();
      auto [id, ready] = todo.back(); todo.pop_back();
      if (memo.contains(id)) continue;
      if (memo.size() > max_substituted_nodes) return invalid;  // the limit of Checker::substitute_nodes
      if (auto it = replace.find(id); it != replace.end()) { memo.emplace(id, it->second); continue; }
      const auto args = arena.nodes[id].args;
      if (args.empty() || arena.nodes[id].op == "fold") { memo.emplace(id, id); continue; }
      if (!ready) {
        todo.emplace_back(id, true);
        for (Id y : args) if (!memo.contains(y)) todo.emplace_back(y, false);
        continue;
      }
      std::vector<Id> xs;
      bool changed = false;
      for (Id y : args) { xs.push_back(memo.at(y)); changed = changed || xs.back() != y; }
      Id out = id;
      if (changed) {
        const Node n = arena.nodes[id];
        const auto v = xs.size() == 1 ? arena.value(xs[0]) : std::nullopt;
        if (n.op == "word" && n.data.size() == 1 && v && v->denominator() == 1)
          out = arena.constant(Q(modz(v->numerator(), pow2(n.data[0].numerator().convert_to<unsigned>()))));
        else if (n.op == "exp2" && v && v->denominator() == 1 && boost::multiprecision::abs(v->numerator()) <= 64) {
          const unsigned k = boost::multiprecision::abs(v->numerator()).convert_to<unsigned>();
          out = arena.constant(v->numerator() >= 0 ? Q(pow2(k)) : Q(Z(1), pow2(k)));
        } else out = checker.reapply(id, xs);
      }
      memo.emplace(id, out);
    }
    return memo.at(x);
  }
  // The sum S whose zero is the condition c.
  std::optional<Id> zero_sum(Id c) const {
    auto l = literal(c);
    if (!l) return {};
    const auto &cmp = arena.nodes[l->compare];
    const bool eq = cmp.tag == "eq", ne = cmp.tag == "ne";
    if ((!eq && !ne) || (eq != l->positive) || cmp.args[1] != arena.zero) return {};
    return cmp.args[0];
  }
  // max(X) >= m from one zero product [M <= m]·[M' != m].
  std::optional<Fact> product_fact(Id product) {
    const auto &n = arena.nodes[product];
    if (n.op != "mul" || n.data.size() != 1 || n.data[0] <= 0 || n.args.size() != 2) return {};
    std::optional<Id> at_most, unequal;
    Id bound = invalid;
    for (Id factor : n.args) {
      auto l = literal(factor);
      if (!l) return {};
      const auto &cmp = arena.nodes[l->compare];
      if (cmp.args.size() != 2 || !arena.value(cmp.args[1])) return {};
      const bool le = cmp.tag == "le" && l->positive, gt = cmp.tag == "gt" && !l->positive;
      const bool ne = (cmp.tag == "ne" && l->positive) || (cmp.tag == "eq" && !l->positive);
      if (le || gt) at_most = cmp.args[0];
      else if (ne) unequal = cmp.args[0];
      else return {};
      if (bound != invalid && bound != cmp.args[1]) return {};
      bound = cmp.args[1];
    }
    if (!at_most || !unequal) return {};
    auto x = leaves(*at_most), y = leaves(*unequal);
    if (!x || !y || *x != *y || !arena.nodes[*at_most].facts.finite) return {};
    return Fact{*x, bound};
  }
  std::optional<std::vector<Fact>> facts(Id c) {
    auto sum = zero_sum(c);
    if (!sum) return {};
    const auto &s = arena.nodes[*sum];
    std::vector<std::pair<Id, Q>> terms;
    if (s.op == "add" && s.args.size() == s.data.size()) for (size_t i = 0; i < s.args.size(); ++i) terms.emplace_back(s.args[i], s.data[i]);
    else terms.emplace_back(*sum, Q(1));
    if (terms.empty() || terms.size() > sentryward::work_bounds::RouteBound(max_products)) { if (!terms.empty()) sentryward::work_bounds::Hit(); return {}; }
    std::vector<Fact> out;
    for (const auto &[t, k] : terms) {
      if (k <= 0) return {};
      auto f = product_fact(t);
      if (!f) return {};
      out.push_back(std::move(*f));
    }
    return out;
  }
  // root rewritten under the facts: a maximum whose operands are X, or X and m, becomes the flat
  // maximum over X. Other nodes are rebuilt from their rewritten operands.
  Id rewrite(Id root, const std::vector<Fact> &facts, std::unordered_map<Id, Id> &memo) {
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    while (!todo.empty()) {
      arena.check();
      auto [id, ready] = todo.back(); todo.pop_back();
      if (memo.contains(id)) continue;
      if (sentryward::work_bounds::Over(++work, max_rewrite_nodes)) throw Unsupported("conditional select rewrite budget");
      const auto &n = arena.nodes[id];
      if (n.op == "max") {
        if (auto x = leaves(id)) {
          Id replaced = invalid;
          for (const auto &f : facts) {
            if (*x == f.operands) { replaced = arena.maximum(f.operands); break; }
            std::vector<Id> with = f.operands;
            with.insert(std::upper_bound(with.begin(), with.end(), f.floor), f.floor);
            if (*x == with) { replaced = arena.maximum(f.operands); break; }
          }
          if (replaced != invalid) { memo.emplace(id, replaced); continue; }
        }
      }
      if (n.args.empty() || n.op == "fold" || n.op == "call") { memo.emplace(id, id); continue; }
      if (!ready) {
        todo.emplace_back(id, true);
        for (Id x : n.args) if (!memo.contains(x)) todo.emplace_back(x, false);
        continue;
      }
      std::vector<Id> args;
      args.reserve(n.args.size());
      bool changed = false;
      for (Id x : n.args) { args.push_back(memo.at(x)); changed |= args.back() != x; }
      memo.emplace(id, changed ? checker.reapply(id, args) : id);
    }
    return memo.at(root);
  }

public:
  std::string last_failure;
  const bool equality_arms;
  explicit ConditionalSelect(Checker &owner, bool equality = false) : checker(owner), arena(owner.arena), equality_arms(equality) {}
  // root with every Select(c, A, B) of the recognized kind whose arms agree under c replaced by
  // B; root itself when none is. Bottom-up; results are memoized across calls (`eliminated`), and
  // the work budget counts only nodes not visited before.
  Id eliminate(Id root) {
    last_failure.clear(); work = 0;
    auto &done = eliminated;
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    size_t removed = 0;
    try {
      while (!todo.empty()) {
        arena.check();
        auto [id, ready] = todo.back(); todo.pop_back();
        if (done.contains(id)) continue;
        if (sentryward::work_bounds::Over(++work, max_rewrite_nodes)) throw Unsupported("conditional select budget");
        const auto &n = arena.nodes[id];
        if (n.args.empty() || n.op == "fold" || n.op == "call") { done.emplace(id, id); continue; }
        if (!ready) {
          todo.emplace_back(id, true);
          for (Id x : n.args) if (!done.contains(x)) todo.emplace_back(x, false);
          continue;
        }
        std::vector<Id> args;
        args.reserve(n.args.size());
        bool changed = false;
        for (Id x : n.args) { args.push_back(done.at(x)); changed |= args.back() != x; }
        Id result = changed ? checker.reapply(id, args) : id;
        const auto &s = arena.nodes[result];
        bool eliminated_here = false;
        if (s.op == "select" && s.args.size() == 3)
          if (auto f = facts(s.args[0])) {
            std::unordered_map<Id, Id> memo;
            if (rewrite(s.args[1], *f, memo) == rewrite(s.args[2], *f, memo)) {
              result = s.args[2];
              ++removed;
              eliminated_here = true;
            }
          }
        if (equality_arms && !eliminated_here && arena.nodes[result].op == "select" && arena.nodes[result].args.size() == 3) {
          const auto arms = arena.nodes[result].args;  // a copy: the substitutions grow the node store
          const Node c = arena.nodes[arms[0]];          // a copy as well
          bool arms_equal = false;
          if (c.op == "compare" && (c.tag == "eq" || c.tag == "ne") && c.args.size() == 2 && c.data.empty() &&
              c.args[0] != c.args[1] && arena.nodes[c.args[0]].facts.finite && arena.nodes[c.args[1]].facts.finite) {
            const bool eq = c.tag == "eq";
            const std::unordered_map<Id, Id> replace{{c.args[1], c.args[0]}};
            const Id when_true = checker.substitute_nodes(arms[1], replace);
            const Id when_false = when_true == invalid ? invalid : checker.substitute_nodes(arms[2], replace);
            if (when_true != invalid && when_true == when_false) {
              result = eq ? arms[2] : arms[1];
              ++arena.stats["conditional_select_equality_arms"];
              ++removed;
              arms_equal = true;
            }
          }
          // The constant direction (see above): x := k for a nonzero constant operand k.
          if (!arms_equal && c.op == "compare" && (c.tag == "eq" || c.tag == "ne") && c.args.size() == 2 &&
              c.data.empty() && c.args[0] != c.args[1])
            for (unsigned side = 0; side < 2 && !arms_equal; ++side) {
              const Id k = c.args[side], x = c.args[1 - side];
              const auto kv = arena.value(k);
              if (!kv || *kv == 0 || arena.value(x) || arena.known_bits(x).integer) continue;
              const std::unordered_map<Id, Id> replace{{x, k}};
              std::unordered_map<Id, Id> memo;
              const Id when_true = substitute(arms[1], replace, memo);
              const Id when_false = when_true == invalid ? invalid : substitute(arms[2], replace, memo);
              if (when_true != invalid && when_true == when_false) {
                result = c.tag == "eq" ? arms[2] : arms[1];
                ++arena.stats["conditional_select_equality_arms"];
                ++arena.stats["conditional_select_constant_equality_arms"];
                ++removed;
                arms_equal = true;
              }
            }
          // The Boolean disjunction (see above): where c = 0, every collected x has the value k.
          if (!arms_equal && c.op != "compare") {
            std::unordered_map<Id, Id> replace;
            size_t visited = 0;
            if (!disjunction_literals(arms[0], true, replace, visited)) replace.clear();
            if (!replace.empty()) {
              // The arms were rebuilt bottom-up by this elimination, the condition (a Fold, not entered) was not:
              // each literal operand x also stands for its own eliminated form done[x], the same value (every
              // elimination is exact), so where c = 0 that form has the value k too.
              std::vector<std::pair<Id, Id>> rebuilt;
              for (const auto &[x, k] : replace)
                if (auto it = done.find(x); it != done.end() && it->second != x) rebuilt.emplace_back(it->second, k);
              for (const auto &[x, k] : rebuilt)
                if (auto [it, inserted] = replace.emplace(x, k); !inserted && it->second != k) { replace.clear(); break; }
            }
            if (!replace.empty()) {
              std::unordered_map<Id, Id> memo;
              const Id when_true = substitute(arms[1], replace, memo);
              const Id when_false = when_true == invalid ? invalid : substitute(arms[2], replace, memo);
              if (when_true != invalid && when_true == when_false) {
                result = arms[1];
                ++arena.stats["conditional_select_equality_arms"];
                ++arena.stats["conditional_select_disjunction_arms"];
                ++removed;
                arms_equal = true;
              }
            }
          }
        }
        done.emplace(id, result);
      }
    } catch (const Unsupported &e) {
      last_failure = e.what();
      return root;
    }
    if (removed) arena.stats["conditional_select_eliminations"] += removed;
    return done.at(root);
  }
};
} // namespace rg
