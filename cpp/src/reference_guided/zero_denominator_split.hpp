#pragma once
#include "checker.hpp"

namespace rg {

// Rule (zero-denominator case split: where the reference is 0/0, a kernel that computes 0/0 or a NaN under exactly the
// same condition counts as the same; otherwise not proven). Used by OnlineSoftmaxPattern for a reference quotient N / D
// or logarithm log(D) whose mass D is a finite, nonnegative sum reduction Call that is not proved positive.
//
// Masks (masks): every instance of D's body is select(c_k, w_k, 0) (or select(c_k', 0, w_k), c_k = the
// complement of c_k') with w_k finite and positive and c_k a comparison of finite values. Then D = 0 exactly
// when every c_k is false (case H0) and D > 0 exactly when some c_k holds (case H+). The c_k are decided from
// the inputs; nothing is assumed about them.
//
// Case H+ (finite_maxima): a kernel maximum M not proved finite (a Max of selects with a -inf arm) is finite
// wherever some c_k holds when, for every k, one of its leaves select(q, y, -inf) / select(q, -inf, y), y
// finite, takes its finite arm whenever c_k holds: q is c_k (first form) or the complement of c_k (second
// form) as the same Arena node, so the same input test. Each covered M is replaced by an opaque finite view of
// itself ("nonempty_maximum"), which is M's value in case H+. A maximum that does not cover every c_k (a block
// maximum over part of D's keys: -inf where only the other part is unmasked) stays as it is, and the caller's
// proof declines when it matters. The caller proves the rewritten kernel equal to the reference with D > 0
// as the case hypothesis.
//
// Case H0 (special_values): both sides are evaluated with every c_k false over IEEE classes (zero, positive,
// negative, finite, +inf, -inf, inf, NaN, unknown): a condition is decided by node identity with c_k or its
// complement, or by its operands' classes; Calls and Folds by their instances. The sides must have the same
// non-finite class: NaN (the reference's 0/0 against a kernel NaN or 0/0), or -inf (log(0) on both sides). A
// maximum with a NaN operand is unknown unless every operand is NaN (PTX max.f32 drops a NaN operand, torch's
// max keeps it), so a NaN is concluded only through operations that propagate it under both semantics.
//
// Exact: H+ and H0 partition the inputs. In H+ every view equals the maximum it replaces, so the caller's
// proof under D > 0 applies to the kernel itself; in H0 both sides take the same IEEE value class.
// Cost: D's count body instantiations (at most RouteBound(4096)); one walk of the kernel DAG; the leaves of
// each non-finite maximum (a Max fold's body instantiated per index); one rebuild of the kernel with the
// views; the H0 evaluations (Calls and Folds by their instances). All under one work bound RouteBound(2^21)
// (a route bound: Hit() when exceeded, so a later round retries with a larger bound).
class ZeroDenominatorCases {
public:
  enum K : unsigned char { Zero, Pos, Neg, Fin, PInf, NInf, Inf, NaN, Unk };
  std::string last_failure;
  size_t covered_maxima = 0, uncovered_maxima = 0, keys = 0;
  K reference_class = Unk, kernel_class = Unk;
  // Renderings for the decline record: the first mask condition, the first kernel leaf condition that is no
  // mask condition, and the first maximum leaf of another form.
  std::string first_mask, first_other_condition, first_other_leaf;
  std::string first_unknown;  // the first node of the H0 evaluation that is unknown with no unknown operand

  explicit ZeroDenominatorCases(Checker &owner)
      : checker(owner), arena(owner.arena), work_limit(sentryward::work_bounds::RouteBound(uint64_t(1) << 21)),
        instance_limit(sentryward::work_bounds::RouteBound(size_t(4096))) {}
  bool exhausted_work() const { return exhausted; }
  static const char *name(K k) {
    static const char *names[] = {"zero", "positive", "negative", "finite", "+inf", "-inf", "inf", "nan", "unknown"};
    return names[k];
  }

  // The mask conditions of D's instances (above). False with last_failure when D's body has another form.
  // D's body pattern must be a Select with one constant-0 arm; its condition and its other arm are instantiated
  // separately at each index k (the instances of the body's two parts: instantiation is compositional), so a
  // large weight (a dot product inside the exponent) is built once per index without the whole body.
  bool masks(Id d) {
    positive_when.clear();
    key_of.clear();
    const Node call = arena.nodes[d];
    if (call.op != "call" || call.data.size() != 1 || call.data[0].denominator() != 1 || call.data[0] < 0 ||
        call.data[0] >= Q(checker.specs.size())) return fail("denominator_not_a_call");
    const Spec spec = checker.specs[call.data[0].numerator().convert_to<Id>()];
    if (spec.maximum || call.args.size() + 1 != spec.slots || spec.count <= 0) return fail("denominator_spec");
    if (spec.count > Z(instance_limit)) { sentryward::work_bounds::Hit(); exhausted = true; return fail("work_bound"); }
    const auto pattern = checker.patterns.nodes[spec.pattern];
    const auto zero_pattern = [&](Id x) { const auto &z = checker.patterns.nodes[x]; return z.op == "const" && z.data.size() == 1 && z.data[0] == 0; };
    if (pattern.op != "select" || pattern.args.size() != 3 || !pattern.data.empty() || !pattern.tag.empty())
      return fail("denominator_body_not_a_masked_term");
    const bool zero_false = zero_pattern(pattern.args[2]), zero_true = zero_pattern(pattern.args[1]);
    if (zero_false == zero_true) return fail("denominator_body_not_a_masked_term");
    std::vector<Id> cap(spec.slots, invalid);
    for (size_t j = 0, i = 0; j < spec.slots; ++j) if (j != spec.axis) cap[j] = call.args[i++];
    // The weight: an exponential whose pattern uses only total operations on finite values is finite and
    // positive at every index (total_pattern); then its instance at k = 0 is built once, as a check of its
    // Facts. Otherwise every instance is built and checked.
    const Id weight_pattern = zero_false ? pattern.args[1] : pattern.args[2];
    const auto &root = checker.patterns.nodes[weight_pattern];
    const bool uniform = (root.op == "exp" || root.op == "exp2") && total_pattern(weight_pattern);
    for (Z k = 0; k < spec.count; ++k) {
      if (!tick(16)) return fail("work_bound");
      cap[spec.axis] = arena.constant(Q(k));
      const Id condition = checker.instantiate_body(pattern.args[0], cap);
      const Id weight = uniform && k > 0 ? arena.one : checker.instantiate_body(weight_pattern, cap);
      if (condition == invalid || weight == invalid) {
        if (first_other_leaf.empty())
          first_other_leaf = std::string(condition == invalid ? "condition" : "weight") + " instance " + k.str() + " of " +
                             checker.patterns.render(spec.pattern, 6);
        return fail("denominator_instances");
      }
      if (!arena.nodes[weight].facts.finite || !arena.nodes[weight].facts.pos || !compare_node(condition))
        return fail("denominator_body_not_a_masked_term");
      const Id c = zero_false ? condition : complement(condition);
      const Id nc = complement(c);
      if (positive_when.contains(c) || positive_when.contains(nc)) return fail("repeated_mask_condition");
      if (first_mask.empty()) first_mask = arena.render(c, 6);
      positive_when.emplace(c, true);
      positive_when.emplace(nc, false);
      key_of.emplace(c, size_t(k));
      key_of.emplace(nc, size_t(k));
    }
    keys = spec.count.convert_to<size_t>();
    return keys > 0 || fail("denominator_without_instances");
  }

  // The kernel with every covered maximum replaced by its finite view (above); the root itself when none is.
  Id finite_maxima(Id root) {
    std::unordered_map<Id, Id> memo;
    {
      std::vector<Id> todo{root};
      std::unordered_set<Id> seen;
      while (!todo.empty()) {
        if (!tick()) return invalid;
        const Id id = todo.back(); todo.pop_back();
        if (!seen.insert(id).second) continue;
        const Node n = arena.nodes[id];
        if (n.facts.finite) continue;  // a finite value's Facts do not change with the views
        if (maximum_op(n) && n.facts.finite_or_negative_infinity()) {
          std::vector<char> covered(keys, 0);
          bool all = false;
          if (covered_keys(id, covered, all) &&
              (all || std::all_of(covered.begin(), covered.end(), [](char x) { return x != 0; }))) {
            memo.emplace(id, arena.intern("nonempty_maximum", {id}, {}, "", Facts{true, false, false}));
            ++covered_maxima;
            continue;
          }
          if (exhausted) return invalid;
          ++uncovered_maxima;
        }
        todo.insert(todo.end(), n.args.begin(), n.args.end());
      }
    }
    if (memo.empty()) return root;
    // Rebuild every non-finite ancestor by its constructor (Folds entered: a view is closed, no capture).
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    while (!todo.empty()) {
      if (!tick()) return invalid;
      auto [id, ready] = todo.back(); todo.pop_back();
      if (memo.contains(id)) continue;
      const Node n = arena.nodes[id];
      if (n.args.empty() || n.facts.finite) { memo.emplace(id, id); continue; }
      if (!ready) {
        todo.emplace_back(id, true);
        for (Id y : n.args) if (!memo.contains(y)) todo.emplace_back(y, false);
        continue;
      }
      std::vector<Id> xs;
      bool changed = false;
      for (Id y : n.args) { xs.push_back(memo.at(y)); changed |= xs.back() != y; }
      memo.emplace(id, changed ? checker.reapply(id, xs) : id);
    }
    return memo.at(root);
  }

  // Whether the rewritten kernel still contains a maximum that is not proved finite outside the views: the
  // case-H+ proof needs finite mass, moment and pivot, so it would decline; checking this first avoids the
  // proof attempt (a decline only, never a proof). O(non-finite nodes of the kernel).
  bool nonfinite_maximum_remains(Id root) {
    std::vector<Id> todo{root};
    std::unordered_set<Id> seen;
    while (!todo.empty()) {
      if (!tick()) return true;
      const Id id = todo.back(); todo.pop_back();
      if (!seen.insert(id).second) continue;
      const Node n = arena.nodes[id];
      if (n.facts.finite || n.op == "nonempty_maximum") continue;
      if (maximum_op(n)) return true;
      todo.insert(todo.end(), n.args.begin(), n.args.end());
    }
    return false;
  }

  // Case H0: the classes of both sides with every mask condition false; true when they are the same
  // non-finite class (NaN, or one signed infinity).
  bool special_values(Id reference, Id kernel) {
    reference_class = evaluate(reference);
    kernel_class = evaluate(kernel);
    if (exhausted) return fail("work_bound");
    if (reference_class != kernel_class || (reference_class != NaN && reference_class != NInf && reference_class != PInf))
      return fail("not_the_same_nonfinite_value_where_the_denominator_is_zero");
    return true;
  }

private:
  Checker &checker;
  Arena &arena;
  // Whether a reference pattern uses only operations that are total on finite values (sums, products,
  // exponentials, constants, slots and coordinate arithmetic, typed reads, and Calls of finite specs whose
  // Facts do not depend on argument domains), so every instance is finite. At most 4096 pattern nodes.
  bool total_pattern(Id root) {
    static const std::unordered_set<std::string> total{"const", "slot", "affine_slot", "affine_param", "derived_coordinate",
        "coordinate_sum", "add", "add_raw", "mul", "exp", "exp2", "read", "readbits", "idiv", "imod"};
    std::vector<Id> todo{root};
    std::unordered_set<Id> seen;
    while (!todo.empty()) {
      const Id id = todo.back(); todo.pop_back();
      if (!seen.insert(id).second) continue;
      if (seen.size() > 4096 || !tick()) return false;
      const auto &n = checker.patterns.nodes[id];
      if (n.op == "call") {
        if (n.data.size() != 1 || n.data[0].denominator() != 1 || n.data[0] < 0 || n.data[0] >= Q(checker.specs.size()))
          return false;
        const auto &called = checker.specs[n.data[0].numerator().convert_to<Id>()];
        if (!called.facts.finite || !called.domains.empty() || called.maximum) return false;
      } else if (!total.contains(n.op) || (n.op == "read" && n.tag.find("\nreal:") == std::string::npos)) {
        return false;  // a read must be a typed real element (finite in the ideal-real model)
      }
      todo.insert(todo.end(), n.args.begin(), n.args.end());
    }
    return true;
  }
  uint64_t work = 0, work_limit;
  size_t instance_limit;
  bool exhausted = false;
  // c_k -> true (finite arm / nonzero term when the node holds), complement(c_k) -> false.
  std::unordered_map<Id, bool> positive_when;
  std::unordered_map<Id, size_t> key_of;
  std::unordered_map<Id, K> classes;

  bool fail(const char *reason) { last_failure = reason; return false; }
  bool tick(uint64_t n = 1) {
    if (exhausted) return false;
    work += n;
    if ((work & 1023) < n) arena.check();
    if (work > work_limit) { exhausted = true; sentryward::work_bounds::Hit(); return false; }
    return true;
  }
  bool compare_node(Id c) const {
    const auto &n = arena.nodes[c];
    return n.op == "compare" && n.args.size() == 2 && n.data.empty() &&
           arena.nodes[n.args[0]].facts.finite && arena.nodes[n.args[1]].facts.finite;
  }
  Id complement(Id c) {
    const Node n = arena.nodes[c];
    return arena.compare(Arena::complement_comparison(n.tag), n.args[0], n.args[1]);
  }
  static bool maximum_op(const Node &n) { return n.op == "max" || (n.op == "fold" && n.tag == "Max"); }
  static bool fold_node(const Node &n) {
    return n.op == "fold" && n.args.size() == 2 && n.data.size() == 2 && n.data[0].denominator() == 1 &&
           n.data[1].denominator() == 1 && n.data[1] >= 0;
  }
  // body with the Fold binder `var` replaced by the index value v. v lies in the binder's domain [0, count), so
  // every node keeps the facts proved for that domain (Checker::reapply, not strict); a Fold that binds var
  // again is not entered. O(nodes of body that depend on var).
  Id instance(Id body, Id var, Id value) {
    std::unordered_map<Id, Id> memo;
    std::vector<std::pair<Id, bool>> todo{{body, false}};
    while (!todo.empty()) {
      if (!tick()) return invalid;
      auto [id, ready] = todo.back(); todo.pop_back();
      if (memo.contains(id)) continue;
      if (id == var) { memo.emplace(id, value); continue; }
      if (!arena.depends(id, var)) { memo.emplace(id, id); continue; }
      const Node n = arena.nodes[id];
      const bool shadow = n.op == "fold" && n.args.size() == 2 && n.data.size() == 2 && n.data[0] == Q(var);
      if (!ready) {
        todo.emplace_back(id, true);
        for (size_t j = 0; j < n.args.size(); ++j)
          if (!(shadow && j == 1) && !memo.contains(n.args[j])) todo.emplace_back(n.args[j], false);
        continue;
      }
      std::vector<Id> args;
      for (size_t j = 0; j < n.args.size(); ++j) args.push_back(shadow && j == 1 ? n.args[j] : memo.at(n.args[j]));
      memo.emplace(id, checker.reapply(id, args));
    }
    return memo.at(body);
  }
  // The instances of a Fold's body at its indices; nothing past the instance bound.
  std::optional<std::vector<Id>> fold_instances(const Node &n) {
    const Id var = n.data[0].numerator().convert_to<Id>();
    const Z count = n.data[1].numerator();
    if (count > Z(instance_limit)) { sentryward::work_bounds::Hit(); exhausted = true; return {}; }
    std::vector<Id> out;
    for (Z v = 0; v < count; ++v) {
      if (!tick(8)) return {};
      const Id part = instance(n.args[1], var, arena.constant(Q(v)));
      if (part == invalid) return {};
      out.push_back(part);
    }
    return out;
  }
  // The keys k whose c_k makes a leaf of m take its finite arm (`all`: a leaf is finite unconditionally), as a
  // memoized union over Max nodes and Max Fold instances, so nested maxima share their leaves' results. False
  // when a leaf has another form.
  struct Cover { bool ok = true, all = false; std::vector<char> keys; };
  std::unordered_map<Id, Cover> covers;
  bool covered_keys(Id m, std::vector<char> &covered, bool &all) {
    std::vector<std::pair<Id, bool>> todo{{m, false}};
    std::unordered_map<Id, std::vector<Id>> parts;  // children of a Max node or a Max Fold
    while (!todo.empty()) {
      if (!tick()) return false;
      auto [id, ready] = todo.back(); todo.pop_back();
      if (covers.contains(id)) continue;
      const Node n = arena.nodes[id];
      Cover c;
      if (arena.neginf(id)) { c.keys.assign(keys, 0); covers.emplace(id, std::move(c)); continue; }
      if (n.facts.finite) { c.all = true; covers.emplace(id, std::move(c)); continue; }
      const bool fold = n.op == "fold" && n.tag == "Max" && fold_node(n);
      if (n.op == "max" || fold) {
        if (!ready) {
          std::vector<Id> children = n.args;
          if (fold) {
            children = {n.args[0]};
            auto instances = fold_instances(n);
            if (!instances) {
              if (first_other_leaf.empty()) first_other_leaf = "uninstantiated fold " + arena.render(id, 4);
              return false;
            }
            children.insert(children.end(), instances->begin(), instances->end());
          }
          todo.emplace_back(id, true);
          for (Id x : children) if (!covers.contains(x)) todo.emplace_back(x, false);
          parts.emplace(id, std::move(children));
          continue;
        }
        c.keys.assign(keys, 0);
        for (Id x : parts.at(id)) {
          const Cover &part = covers.at(x);
          if (!part.ok) { c.ok = false; break; }
          if (part.all) { c.all = true; continue; }
          for (size_t k = 0; k < keys; ++k) c.keys[k] |= part.keys[k];
        }
        covers.emplace(id, std::move(c));
        continue;
      }
      c.keys.assign(keys, 0);
      if (n.op == "select" && n.args.size() == 3) {
        const bool low_true = arena.neginf(n.args[1]), low_false = arena.neginf(n.args[2]);
        if (low_true == low_false || !arena.nodes[low_true ? n.args[2] : n.args[1]].facts.finite) {
          if (first_other_leaf.empty()) first_other_leaf = arena.render(id, 6);
          c.ok = false;
        } else if (const auto found = positive_when.find(n.args[0]); found == positive_when.end()) {
          if (first_other_condition.empty()) first_other_condition = arena.render(n.args[0], 6);  // covers no key
        } else if (found->second == low_false) {
          // The finite arm is taken when the condition holds (low_false) or fails (low_true).
          c.keys[key_of.at(n.args[0])] = 1;
        }
      } else {
        if (first_other_leaf.empty()) first_other_leaf = arena.render(id, 6);
        c.ok = false;
      }
      covers.emplace(id, std::move(c));
    }
    const Cover &result = covers.at(m);
    if (!result.ok) return false;
    all = result.all;
    covered = result.keys;
    return true;
  }

  static bool finite_class(K k) { return k == Zero || k == Pos || k == Neg || k == Fin; }
  static bool infinite_class(K k) { return k == PInf || k == NInf || k == Inf; }
  static int sign(K k) {  // -1, 0, +1, or 2 when unknown
    switch (k) { case Zero: return 0; case Pos: case PInf: return 1; case Neg: case NInf: return -1; default: return 2; }
  }
  static K scaled(K k, const Q &c) {
    if (c == 0) return infinite_class(k) || k == NaN ? NaN : k == Unk ? Unk : Zero;
    if (c > 0) return k;
    switch (k) { case Pos: return Neg; case Neg: return Pos; case PInf: return NInf; case NInf: return PInf; default: return k; }
  }
  static K from_facts(const Node &n) {
    if (!n.facts.finite) return Unk;
    if (n.facts.pos) return Pos;
    if (n.bounds && n.bounds->second < 0) return Neg;
    if (n.bounds && n.bounds->first == 0 && n.bounds->second == 0) return Zero;
    return Fin;
  }
  static K add(const std::vector<std::pair<K, Q>> &terms) {
    bool plus = false, minus = false, unsigned_inf = false, any_pos = false, any_neg = false, any_fin = false;
    size_t infinities = 0;
    for (const auto &[k0, c] : terms) {
      const K k = scaled(k0, c);
      if (k == NaN) return NaN;
      if (k == Unk) return Unk;
      if (k == PInf) { plus = true; ++infinities; }
      else if (k == NInf) { minus = true; ++infinities; }
      else if (k == Inf) { unsigned_inf = true; ++infinities; }
      else if (k == Pos) any_pos = true;
      else if (k == Neg) any_neg = true;
      else if (k == Fin) any_fin = true;
    }
    if (plus && minus) return NaN;
    if (unsigned_inf) return infinities == 1 ? Inf : Unk;
    if (plus) return PInf;
    if (minus) return NInf;
    if (any_fin || (any_pos && any_neg)) return Fin;
    return any_pos ? Pos : any_neg ? Neg : Zero;
  }
  static K product(const Q &scalar, const std::vector<K> &factors) {
    bool zero = scalar == 0, maybe_zero = false, infinite = false, unknown_sign = false;
    int s = scalar > 0 ? 1 : scalar < 0 ? -1 : 0;
    for (K k : factors) {
      if (k == NaN) return NaN;
      if (k == Unk) return Unk;
      if (k == Zero) zero = true;
      else if (k == Fin) maybe_zero = unknown_sign = true;
      else if (infinite_class(k)) infinite = true;
      const int t = sign(k);
      if (t == 2) unknown_sign = true; else if (t != 0) s *= t;
    }
    if (infinite) {
      if (zero) return NaN;
      if (maybe_zero) return Unk;
      return unknown_sign ? Inf : s > 0 ? PInf : NInf;
    }
    if (zero) return Zero;
    if (unknown_sign) return Fin;
    return s > 0 ? Pos : Neg;
  }
  static K maximum(const std::vector<K> &xs) {
    bool all_nan = !xs.empty(), special = false, plus = false, all_minus = true, any_pos = false, all_zero = true;
    for (K k : xs) {
      all_nan &= k == NaN;
      if (k == NaN || k == Unk || k == Inf) special = true;
      if (k == PInf) plus = true;
      if (k != NInf) all_minus = false;
      if (k == Pos) any_pos = true;
      if (k != Zero && k != NInf) all_zero = false;
    }
    if (all_nan) return NaN;
    if (special) return Unk;
    if (plus) return PInf;
    if (all_minus) return NInf;
    return any_pos ? Pos : all_zero ? Zero : Fin;
  }
  // The truth of a comparison from its operands' classes: 1, 0, or -1 (open).
  static int compare_classes(const std::string &tag, K x, K y) {
    if (x == NaN || y == NaN) return tag == "ne" ? 1 : 0;
    // Ranks: -inf < negative < zero < positive < +inf; finite of unknown sign and unknown are open.
    const auto rank = [](K k) { return k == NInf ? 0 : k == Neg ? 1 : k == Zero ? 2 : k == Pos ? 3 : k == PInf ? 4 : -1; };
    const int rx = rank(x), ry = rank(y);
    if (rx < 0 || ry < 0) return -1;
    // Two values of one finite nonzero sign are not ordered by their classes.
    if (rx == ry && (rx == 1 || rx == 3)) return -1;
    if (tag == "eq") return rx == ry;
    if (tag == "ne") return rx != ry;
    if (tag == "lt") return rx < ry;
    if (tag == "le") return rx <= ry;
    if (tag == "gt") return rx > ry;
    if (tag == "ge") return rx >= ry;
    return -1;
  }
  K evaluate(Id root) {
    std::vector<std::pair<Id, bool>> todo{{root, false}};
    std::unordered_map<Id, std::vector<Id>> instances;  // of Folds and Calls, built once
    while (!todo.empty()) {
      if (!tick()) return Unk;
      const auto [id, ready] = todo.back(); todo.pop_back();
      if (classes.contains(id)) continue;
      const Node n = arena.nodes[id];
      if (auto it = positive_when.find(id); it != positive_when.end()) {
        classes.emplace(id, it->second ? Zero : Pos);  // H0: c_k false, its complement true
        continue;
      }
      if (auto v = arena.value(id)) { classes.emplace(id, *v == 0 ? Zero : *v > 0 ? Pos : Neg); continue; }
      if (n.op == "infinity") { classes.emplace(id, n.data.size() == 1 && n.data[0] > 0 ? PInf : NInf); continue; }
      if (n.op == "undefined") { classes.emplace(id, NaN); continue; }
      const bool fold = (n.tag == "Sum" || n.tag == "Max") && fold_node(n);
      std::vector<Id> children;
      if (fold || n.op == "call") {
        auto found = instances.find(id);
        if (found == instances.end()) {
          std::optional<std::vector<Id>> parts;
          if (fold) {
            parts = fold_instances(n);
            if (parts) parts->insert(parts->begin(), n.args[0]);
          } else parts = checker.call_instances(id, instance_limit);
          if (exhausted) return Unk;
          if (!parts) { classes.emplace(id, from_facts(n)); continue; }
          found = instances.emplace(id, std::move(*parts)).first;
        }
        children = found->second;
      } else if (n.op == "add" || n.op == "add_raw" || n.op == "mul" || n.op == "exp" || n.op == "exp2" ||
                 n.op == "recip" || n.op == "log" || n.op == "log2" || n.op == "max" || n.op == "compare") {
        children = n.args;
      } else if (n.op == "select" && n.args.size() == 3) {
        // The condition first, then only the arm it takes (both when it is open).
        if (!classes.contains(n.args[0])) { todo.emplace_back(id, false); todo.emplace_back(n.args[0], false); continue; }
        const K c = classes.at(n.args[0]);
        const int truth = c == Zero ? 0 : (c == Pos || c == Neg) ? 1 : -1;
        if (truth == 1) children = {n.args[1]};
        else if (truth == 0) children = {n.args[2]};
        else children = {n.args[1], n.args[2]};
        bool pending = false;
        for (Id x : children) if (!classes.contains(x)) {
          if (!pending) todo.emplace_back(id, false);
          pending = true;
          todo.emplace_back(x, false);
        }
        if (pending) continue;
        K result;
        if (truth >= 0) result = classes.at(children[0]);
        else {
          const K x = classes.at(n.args[1]), y = classes.at(n.args[2]);
          result = x == y && x != Fin && x != Inf && x != Unk ? x : finite_class(x) && finite_class(y) ? Fin : Unk;
        }
        classes.emplace(id, result);
        continue;
      } else {
        classes.emplace(id, from_facts(n));
        if (!n.facts.finite && first_unknown.empty()) first_unknown = "opaque " + arena.render(id, 5);
        continue;
      }
      if (!ready) {
        todo.emplace_back(id, true);
        for (Id child : children) if (!classes.contains(child)) todo.emplace_back(child, false);
        continue;
      }
      std::vector<K> ks;
      for (Id child : children) ks.push_back(classes.at(child));
      K result = Unk;
      if (fold || n.op == "call") {
        const bool maximum_reduction = fold ? n.tag == "Max" : checker.specs[n.data[0].numerator().convert_to<Id>()].maximum;
        if (maximum_reduction) result = maximum(ks);
        else {
          std::vector<std::pair<K, Q>> terms;
          for (K k : ks) terms.emplace_back(k, Q(1));
          result = add(terms);
        }
      } else if (n.op == "add" || n.op == "add_raw") {
        std::vector<std::pair<K, Q>> terms;
        for (size_t j = 0; j < ks.size(); ++j) terms.emplace_back(ks[j], j < n.data.size() ? n.data[j] : Q(1));
        result = add(terms);
      } else if (n.op == "mul") result = product(n.data.empty() ? Q(1) : n.data[0], ks);
      else if (n.op == "exp" || n.op == "exp2") {
        const K k = ks.at(0);
        result = k == NaN ? NaN : k == NInf ? Zero : k == PInf ? PInf : finite_class(k) ? Pos : Unk;
      } else if (n.op == "recip") {
        const K k = ks.at(0);
        result = k == NaN ? NaN : k == Zero ? Inf : k == Pos ? Pos : k == Neg ? Neg : infinite_class(k) ? Zero : Unk;
      } else if (n.op == "log" || n.op == "log2") {
        const K k = ks.at(0);
        result = k == NaN || k == Neg || k == NInf ? NaN : k == Zero ? NInf : k == Pos ? Fin : k == PInf ? PInf : Unk;
      } else if (n.op == "max") result = maximum(ks);
      else if (n.op == "compare" && ks.size() == 2) {
        const int truth = compare_classes(n.tag, ks[0], ks[1]);
        result = truth == 1 ? Pos : truth == 0 ? Zero : from_facts(n);
      }
      // A node proved finite (its Facts hold for every input, the case's included) is finite: its Facts refine an
      // unknown or sign-less class; a non-finite class against them is a contradiction and stays unknown.
      if (n.facts.finite) {
        if (result == Unk || result == Fin) result = from_facts(n);
        else if (!finite_class(result)) result = Unk;
      }
      if (result == Unk && first_unknown.empty() && std::none_of(ks.begin(), ks.end(), [](K k) { return k == Unk; })) {
        first_unknown = arena.render(id, 5) + " <-";
        for (K k : ks) first_unknown += std::string(" ") + name(k);
      }
      classes.emplace(id, result);
    }
    return classes.at(root);
  }
};

} // namespace rg
