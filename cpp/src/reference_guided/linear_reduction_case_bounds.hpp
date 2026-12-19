#pragma once
#include "linear_reduction_pattern.hpp"

namespace rg {

// The exponents e_1..e_n (one base) of a product of exponentials with a scalar in (0, 1], not all
// finite: the product is at most 1 when every e_j is finite or -inf and the case fixes X < k or
// X <= k with k <= 0 (a true lt/le, or a false ge/gt: X has no NaN), X the unreordered sum of
// exactly these exponents (add_raw, every coefficient 1, the same multiset). If some e_j is -inf,
// its exponential is 0 and the others are finite and positive, so the product is 0; otherwise X is
// the real sum E of the exponents and E < k <= 0 (or E <= k <= 0), so the product is at most its
// scalar. Exact. O(fixed * n log n).
inline auto CaseAnalysis::raw_exponents_at_most_zero(const std::vector<Id> &exponents, const CaseFix &fixed) -> bool {
  for (Id e : exponents) if (!arena.nodes[e].facts.finite_or_negative_infinity()) return false;
  std::vector<Id> wanted = exponents;
  std::sort(wanted.begin(), wanted.end());
  for (const auto &[c, truth] : fixed) {
    const auto &m = arena.nodes[c];
    if (m.op != "compare" || m.args.size() != 2) continue;
    if (!(truth && (m.tag == "lt" || m.tag == "le")) && !(!truth && (m.tag == "ge" || m.tag == "gt"))) continue;
    const auto k = arena.value(m.args[1]);
    if (!k || *k > 0) continue;
    const auto &sum = arena.nodes[m.args[0]];
    if (sum.op != "add_raw" || sum.data != std::vector<Q>(sum.args.size(), Q(1))) continue;
    std::vector<Id> terms = sum.args;
    std::sort(terms.begin(), terms.end());
    if (terms == wanted) { ++arena.stats["linear_reduction_vote_raw_exponent_bounds"]; return true; }
  }
  return false;
}

inline auto CaseAnalysis::at_most_one_by_arms(Id x, CaseFix &path, size_t &leaves) -> bool {
  const auto &n = arena.nodes[x];
  if (n.op == "select" && n.args.size() == 3) {
    if (path.size() >= vote_arm_depth) return false;
    const Id c = n.args[0], yes = n.args[1], no = n.args[2];
    for (const bool truth : {true, false}) {
      path.emplace_back(c, truth);
      const bool ok = at_most_one_by_arms(truth ? yes : no, path, leaves);
      path.pop_back();
      if (!ok) return false;
    }
    return true;
  }
  ++leaves;
  return at_most_one(x, path);
}

// x <= 1 in a resolved case: a constant at most 1, or a product of exponentials (scalar factor
// in (0, 1]) whose summed exponent E is at most 0, by its bounds or because the case fixes
// X < k or X <= k (a true lt/le or a false ge/gt of finite X) with E - X a constant d and
// k + d <= 0. Exact.
// A bounded structural order proof. Max is above each operand; a Select
// is above a value only if both arms are. No predicate assumptions are added.
inline auto CaseAnalysis::maximum_dominates(Id upper, Id lower) -> bool {
  std::map<std::pair<Id, Id>, bool> memo;
  size_t work = 0;
  std::function<bool(Id, Id)> prove = [&](Id u, Id l) -> bool {
    arena.check();
    if (sentryward::work_bounds::Over(++work, size_t(512))) return false;
    if (u == l) return true;
    if (!arena.nodes[u].facts.finite || !arena.nodes[l].facts.finite) return false;
    const auto key = std::pair(u, l);
    if (auto it = memo.find(key); it != memo.end()) return it->second;
    const auto &un = arena.nodes[u], &ln = arena.nodes[l];
    bool result = false;
    if (ln.op == "max")
      result = std::all_of(ln.args.begin(), ln.args.end(), [&](Id v) { return prove(u, v); });
    else if (ln.op == "select" && ln.args.size() == 3)
      result = prove(u, ln.args[1]) && prove(u, ln.args[2]);
    else if (un.op == "max")
      result = std::any_of(un.args.begin(), un.args.end(), [&](Id v) { return prove(v, l); });
    else if (un.op == "select" && un.args.size() == 3)
      result = prove(un.args[1], l) && prove(un.args[2], l);
    memo.emplace(key, result);
    return result;
  };
  return prove(upper, lower);
}

inline auto CaseAnalysis::at_most_one(Id x, const CaseFix &fixed) -> bool {
  if (auto v = arena.value(x)) return *v <= 1;
  const auto &n = arena.nodes[x];
  std::vector<Id> exponents; bool base2 = true;
  if (n.op == "exp2" || n.op == "exp") { exponents.push_back(n.args[0]); base2 = n.op == "exp2"; }
  else if (n.op == "mul" && n.data.size() == 1 && n.data[0] > 0 && n.data[0] <= 1) {
    for (Id f : n.args) {
      const auto &m = arena.nodes[f];
      if ((m.op != "exp2" && m.op != "exp") || m.args.size() != 1) return false;
      if (!exponents.empty() && base2 != (m.op == "exp2")) return false;
      base2 = m.op == "exp2"; exponents.push_back(m.args[0]);
    }
  } else return false;
  if (exponents.empty()) return false;
  if (std::any_of(exponents.begin(), exponents.end(), [&](Id e) { return !arena.nodes[e].facts.finite; }))
    return raw_exponents_at_most_zero(exponents, fixed);
  const Id sum = arena.add(exponents);
  if (arena.nodes[sum].bounds && arena.nodes[sum].bounds->second <= 0) return true;
  const auto &difference = arena.nodes[sum];
  if (difference.op == "add" && difference.args.size() == 2 && difference.data.size() == 2 &&
      difference.data[0] == -difference.data[1] && difference.data[0] != 0) {
    const size_t positive = difference.data[0] > 0 ? 0 : 1;
    if (maximum_dominates(difference.args[1 - positive], difference.args[positive])) {
      ++arena.stats["linear_reduction_maximum_rescale_bounds"];
      return true;
    }
  }
  // X < k or X <= k: a true lt/le, or a false ge/gt (complements on finite operands).
  for (const auto &[c, truth] : fixed) {
    const auto &m = arena.nodes[c];
    if (m.op != "compare" || m.args.size() != 2) continue;
    if (!(truth && (m.tag == "lt" || m.tag == "le")) && !(!truth && (m.tag == "ge" || m.tag == "gt"))) continue;
    const auto k = arena.value(m.args[1]);
    if (!k || !arena.nodes[m.args[0]].facts.finite) continue;
    if (auto d = arena.value(arena.sub(sum, m.args[0])); d && *k + *d <= 0) return true;
  }
  return false;
}

// Whether x = y wherever guard != 0: in every case of the Select conditions met in x, y and the
// guard, the guard resolves to 0 or x = y by the exact EP equality (both finite). At most
// 2^case_variable_limit cases, each a rebuild of at most case_rebuild_limit nodes plus one EP
// equality.
// Whether x is a finite value in the case `fixed`: by its facts, or built from such values by
// sums, products and exponentials, by the reciprocal of a value the case fixes nonzero, or by the
// logarithm of a value the case fixes positive (the criteria of resolve()'s reciprocal and
// logarithm rules). Anything else, and anything beyond case_rebuild_limit nodes, counts as not
// finite. Used only to label an accepted case (case_equal), never to accept one.
inline auto LinearReductionPattern::finite_in_case(Id x, const CaseFix &fixed) -> bool {
  std::unordered_map<Id, bool> known; std::unordered_map<Id, Id> memo; std::vector<Id> open; size_t work = 0;
  const auto truth = [&](const char *tag, Id v) {
    return case_truth(resolve(arena.compare(tag, v, arena.zero), fixed, memo, open, work), fixed);
  };
  std::function<bool(Id)> finite = [&](Id id) -> bool {
    if (arena.nodes[id].facts.finite) return true;
    if (auto it = known.find(id); it != known.end()) return it->second;
    if (++work > case_rebuild_limit) { sentryward::work_bounds::Hit(); throw CaseMiss{}; }
    const std::string op = arena.nodes[id].op; const auto args = arena.nodes[id].args;
    bool result = false;
    if (op == "mul" || op == "add" || op == "add_raw" || op == "exp" || op == "exp2")
      result = !args.empty() && std::all_of(args.begin(), args.end(), finite);
    else if (op == "recip" && args.size() == 1)
      result = finite(args[0]) && (truth("eq", args[0]) == 0 || truth("le", args[0]) == 0 || truth("ge", args[0]) == 0);
    else if ((op == "log" || op == "log2") && args.size() == 1)
      result = finite(args[0]) && truth("le", args[0]) == 0;
    known.emplace(id, result);
    return result;
  };
  try { return finite(x); } catch (const CaseMiss &) { return false; }
}

// A case in which both values resolve to one node is accepted: the two sides are then the same
// expression, so the same value or the same undefinedness. Where that node is not a finite value
// in the case (finite_in_case; -inf of an empty log-sum-exp row, for example), this is equality of
// partial functions and not a total value proof (the EP engine refuses a non-finite side). Each
// successful analysis with such a case is counted in linear_reduction_case_nonfinite_identities;
// the comparison labels a family proved with one accordingly (comparison.cpp,
// equivalence_contract).
inline auto LinearReductionPattern::case_equal(Id x, Id y, Id guard) -> bool {
  CaseFix fixed; size_t cases = 0; bool equal = false, nonfinite_identity = false;
  try {
    equal = all_cases({x, y, guard},
        [&](const std::vector<Id> &v, const CaseFix &f) {
          // The guard is 0 in this case: a constant 0, or a fixed (or complementary) condition.
          if (case_truth(v[2], f) == 0) return true;
          if (v[0] == v[1]) { nonfinite_identity = nonfinite_identity || !finite_in_case(v[0], f); return true; }
          if (!arena.nodes[v[0]].facts.finite || !arena.nodes[v[1]].facts.finite) {
            // Logarithms of values this case fixes positive are finite here: as finite_part atoms
            // (case_finite_rebuild) both values may become finite sums the EP engine compares. An
            // identity proved with such an atom holds for every real value of it. Exact.
            bool ok = true;
            const Id x = case_finite_rebuild(v[0], f, ok), y = case_finite_rebuild(v[1], f, ok);
            if (!ok || !arena.nodes[x].facts.finite || !arena.nodes[y].facts.finite) return false;
            ++arena.stats["linear_reduction_case_finite_logarithm_comparisons"];
            try { return checker.scalar.equal(x, y); } catch (const Unsupported &) { return false; }
          }
          try { return checker.scalar.equal(v[0], v[1]); } catch (const Unsupported &) { return false; }
        }, fixed, cases, {2});
  } catch (const CaseMiss &) { equal = false; }
  arena.stats["linear_reduction_case_split_cases"] += cases;
  if (!equal) ++arena.stats["linear_reduction_case_split_declines"];
  else if (nonfinite_identity) ++arena.stats["linear_reduction_case_nonfinite_identities"];
  return equal;
}

// v rebuilt for one case: each logarithm L (log or log2) of a finite nonnegative argument that the
// case fixes positive ([arg <= 0] false) becomes the atom finite_part(L), and sums (add, add_raw)
// and products above it are rebuilt by their constructors (so finite parts merge). A finite node
// is kept. Any other non-finite node sets ok = false. O(nodes of v).
// finite_part(x) denotes x where x is finite and 0 elsewhere: a total function, so the node's
// facts (finite; no sign, no bounds) hold on every input, not only in this case, and a hash-consed
// finite_part node reached from any other expression means the same. The EP engine keeps a finite
// node as an opaque atom. Within the case L is finite (arg > 0), so finite_part(L) = L and the
// rebuilt value equals v there; an identity proved with the atom holds for every real value of it.
inline auto LinearReductionPattern::case_finite_rebuild(Id v, const CaseFix &fixed, bool &ok) -> Id {
  if (!ok) return v;
  const auto &n = arena.nodes[v];
  if (n.facts.finite) return v;
  const std::string op = n.op;
  const auto args = n.args;
  const auto data = n.data;
  if ((op == "log" || op == "log2") && args.size() == 1 && arena.nodes[args[0]].facts.finite && arena.nodes[args[0]].facts.nn) {
    // [arg <= 0] as it stands first: where the fixed conditions decide it (the same comparison, an
    // alias, or [arg == 0] for this nonnegative arg), its truth is that of the rebuilt comparison too
    // (resolve(x) = x on the case's inputs), and the arg's own Selects need no rebuild. Exact.
    const Id nonpositive = arena.compare("le", args[0], arena.zero);
    if (case_truth(nonpositive, fixed) == 0) {
      ++arena.stats["linear_reduction_case_decided_logarithm_arguments"];
      return arena.intern("finite_part", {v}, {}, "", {true, false, false});
    }
    std::unordered_map<Id, Id> memo; std::vector<Id> open; size_t work = 0;
    try {
      if (case_truth(resolve(nonpositive, fixed, memo, open, work), fixed) == 0)
        return arena.intern("finite_part", {v}, {}, "", {true, false, false});
    } catch (const CaseMiss &) {}
    ok = false; return v;
  }
  if ((op == "add" || op == "add_raw") && args.size() == data.size()) {
    std::vector<Id> terms;
    for (size_t j = 0; j < args.size(); ++j) terms.push_back(arena.mul({arena.constant(data[j]), case_finite_rebuild(args[j], fixed, ok)}));
    return ok ? arena.add(std::move(terms)) : v;
  }
  if (op == "mul" && data.size() == 1) {
    std::vector<Id> factors{arena.constant(data[0])};
    for (Id x : args) factors.push_back(case_finite_rebuild(x, fixed, ok));
    return ok ? arena.mul(std::move(factors)) : v;
  }
  ok = false;
  return v;
}

// x and y without the factors their products share (same node, with multiplicity): for
// x = d K_1..K_n X and y = e K_1..K_n Y returns (d X, e Y); (x, y) itself when they share no
// factor or one of them is not finite. O(factors log factors).
inline auto LinearReductionPattern::without_common_factors(Id x, Id y) -> std::pair<Id, Id> {
  if (!arena.nodes[x].facts.finite || !arena.nodes[y].facts.finite) return {x, y};
  const auto factors = [&](Id v) {
    const auto &n = arena.nodes[v];
    return n.op == "mul" && n.data.size() == 1 ? std::pair(n.args, n.data[0]) : std::pair(std::vector<Id>{v}, Q(1));
  };
  auto [fx, dx] = factors(x);
  auto [fy, dy] = factors(y);
  std::multiset<Id> other(fy.begin(), fy.end());
  std::vector<Id> rx{arena.constant(dx)}, ry{arena.constant(dy)};
  bool shared = false;
  for (Id f : fx) {
    if (auto it = other.find(f); it != other.end()) { other.erase(it); shared = true; }
    else rx.push_back(f);
  }
  if (!shared) return {x, y};
  ry.insert(ry.end(), other.begin(), other.end());
  return {arena.mul(rx), arena.mul(ry)};
}

// A coefficient as (rational scalar q, non-constant factors K): q * K. A constant is (q, {}); a product
// node is (its scalar, its factors); any other node x is (1, {x}). O(factors).
inline auto LinearReductionPattern::scalar_split(const Arena &arena, Id coefficient) -> std::pair<Q, std::vector<Id>> {
  if (auto c = arena.value(coefficient)) return {*c, {}};
  const auto &n = arena.nodes[coefficient];
  if (n.op == "mul" && n.data.size() == 1) return {n.data[0], n.args};
  return {Q(1), {coefficient}};
}

// Rule (rescaled coefficients; see the declaration). Every other group of `target` whose coefficient has
// the base's non-constant factors joins the base tentatively; the joined group replaces them only when it
// is complete. premise / guard_before: merge_case_equal_groups' support records (each joining group's
// own guard is a premise of the target's support, as for a direct merge). True when the groups joined.
inline auto LinearReductionPattern::rebase_scaled_groups(Form &form, size_t target, const Key &base,
                                                         std::map<Id, Id> *premise,
                                                         const std::map<Id, Id> *guard_before) -> bool {
  const auto found = form.groups.find(base);
  if (found == form.groups.end()) return false;
  const auto [qb, kb] = scalar_split(arena, base.coefficient);
  if (qb == 0) return false;
  std::vector<Key> joining;
  for (const auto &[key, group] : form.groups) {
    tick();
    if (key.target != target || key.coefficient == base.coefficient) continue;
    const auto [qg, kg] = scalar_split(arena, key.coefficient);
    if (qg != 0 && kg == kb) joining.push_back(key);
  }
  if (joining.empty()) return false;
  Group joined = found->second;
  Id residual = form.residual;
  for (const Key &key : joining) {
    const Group &group = form.groups.at(key);
    const Q qg = scalar_split(arena, key.coefficient).first;
    joined.piece = concat(joined.piece, group.piece);
    joined.witness = sum_witness(joined.witness, scale_witness(group.witness, arena.constant(qb / qg)));
    joined.multiplicity += group.multiplicity;
    if (joined.guard != group.guard) joined.guard = arena.one;
    residual = sum_witness(residual, scale_witness(group.witness, arena.constant(Q(1) - qb / qg)));
  }
  if (!complete(base, joined)) return false;
  for (const Key &key : joining) {
    if (premise && guard_before) premise->emplace(key.coefficient, guard_before->at(key.coefficient));
    form.groups.erase(key);
  }
  form.groups.at(base) = joined;
  form.residual = residual;
  arena.stats["linear_reduction_rescaled_group_merges"] += joining.size();
  return true;
}

// rebase_scaled_groups for every target with several groups, the base being its group of largest
// multiplicity (as in merge_case_equal_groups). Used where the form is closed without that merge
// (close_shared_sums).
inline auto LinearReductionPattern::rebase_all_scaled_groups(Form &form) -> void {
  std::map<size_t, Key> bases;
  std::map<size_t, size_t> counts;
  for (const auto &[key, group] : form.groups) {
    ++counts[key.target];
    auto it = bases.find(key.target);
    if (it == bases.end() || group.multiplicity > form.groups.at(it->second).multiplicity) bases.insert_or_assign(key.target, key);
  }
  for (const auto &[target, base] : bases)
    if (counts[target] > 1) rebase_scaled_groups(form, target, base, nullptr, nullptr);
}

inline auto LinearReductionPattern::merge_case_equal_groups(Form &form) -> void {
  std::map<size_t, std::vector<Key>> by_target;
  for (const auto &[key, group] : form.groups) by_target[key.target].push_back(key);
  for (auto &[target, keys] : by_target) {
    // Each group's guard before any merge (1 when unknown), and the premise of each group that joins
    // (support_premises below).
    std::map<Id, Id> guard_before, premise;
    for (const auto &key : keys) {
      const Id g = form.groups.at(key).guard;
      guard_before.emplace(key.coefficient, g == invalid ? arena.one : g);
    }
    if (keys.size() < 2) { support_premises[target] = {guard_before.begin()->second}; continue; }
    Key base = keys.front();
    for (const auto &key : keys)
      if (form.groups.at(key).multiplicity > form.groups.at(base).multiplicity) base = key;
    for (const auto &key : keys) {
      if (key.coefficient == base.coefficient) continue;
      const Group &group = form.groups.at(key);
      const Id guard = group.guard == invalid ? arena.one : group.guard;
      // c_g = K * x and c_b = K * y with the same factors K: x = y gives c_g = c_b. The shared
      // factors' own Selects then stay out of the case analysis; the whole coefficients are
      // compared only where that declines.
      const auto [x, y] = without_common_factors(key.coefficient, base.coefficient);
      // Rule (coefficients equal in local form, Checker::local_index_form): two coefficients of one
      // target whose local forms agree are one value on every input (e.g. two spellings of the same
      // running maximum, nested differently); the groups merge as on a case equality. Pair-local.
      if (!((x != key.coefficient || y != base.coefficient) && case_equal(x, y, guard)) &&
          !case_equal(key.coefficient, base.coefficient, guard)) {
        // A coefficient holds the running maxima of whole rows of scores: a larger walk than an index.
        if (checker.local_index_form(key.coefficient, sentryward::work_bounds::RouteBound(merge_form_limit)) !=
            checker.local_index_form(base.coefficient, sentryward::work_bounds::RouteBound(merge_form_limit))) continue;
        ++arena.stats["linear_reduction_local_form_merges"]; ++local_form_merges;
      }
      const Group moved = group;
      form.groups.erase(key);
      Group &into = form.groups.at(base);
      into.piece = concat(into.piece, moved.piece);
      into.witness = sum_witness(into.witness, moved.witness);
      into.multiplicity += moved.multiplicity;
      if (into.guard != moved.guard) into.guard = arena.one;
      ++arena.stats["linear_reduction_case_split_merges"];
      premise.emplace(key.coefficient, guard_before.at(key.coefficient));
    }
    if (std::any_of(keys.begin(), keys.end(), [&](const Key &key) {
          return key.coefficient != base.coefficient && form.groups.contains(key); }))
      rebase_scaled_groups(form, target, base, &premise, &guard_before);
    if (std::any_of(keys.begin(), keys.end(), [&](const Key &key) {
          return key.coefficient != base.coefficient && form.groups.contains(key); }))
      merge_by_finiteness_chain(form, keys, base, premise);
    if (std::none_of(keys.begin(), keys.end(), [&](const Key &key) {
          return key.coefficient != base.coefficient && form.groups.contains(key); })) {
      std::vector<Id> premises{guard_before.at(base.coefficient)};
      for (const auto &[c, f] : premise)
        if (std::find(premises.begin(), premises.end(), f) == premises.end()) premises.push_back(f);
      support_premises[target] = std::move(premises);
    }
  }
}

} // namespace rg
