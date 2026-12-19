#pragma once
// The exact case analysis over Select conditions of LinearReductionPattern (its base class), and the any-of vote
// readers that use it (VoteReadings). The member definitions are in linear_reduction_cases.hpp,
// linear_reduction_case_bounds.hpp and linear_reduction_atoms.hpp (included by linear_reduction_pattern.hpp).
#include "checker.hpp"
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rg {

struct VoteReadings;

// The case analysis with its mode state: the chain-lemma mode (finite_cases, case_finite, support_finite) and the
// light case mode (light_cases, atom_aliases), which LinearReductionPattern's routes set while they run.
class CaseAnalysis {
protected:
  Checker &checker;
  Arena &arena;
  friend struct VoteReadings;

public:
  explicit CaseAnalysis(Checker &owner) : checker(owner), arena(owner.arena) {}
  // ---- Exact case analysis over Select conditions -------------------------------------------------
  // A case fixes the truth of some (rebuilt) condition nodes. resolve() rebuilds a value under a
  // case: a Select whose rebuilt condition is a constant, a fixed condition, or the complement of a
  // fixed comparison becomes the chosen arm (only that arm is rebuilt); any other Select is kept and
  // its rebuilt condition is reported as open. Folds and Calls are not entered: a condition under a
  // binder is not one value. Each rebuilt node is the Arena's own constructor applied to rebuilt
  // operands (Checker::reapply), so resolve(x) equals x on every input whose conditions have the
  // fixed truths. Work is bounded by case_rebuild_limit nodes per case.
  // The comparison's bounds (Checker::case_variable_limit, case_rebuild_limit; default 6 and 20000).
  const size_t case_variable_limit = checker.case_variable_limit, case_rebuild_limit = checker.case_rebuild_limit;
  struct CaseMiss {};
  // A case of a chain lemma (finite_cases) that no input satisfies: a value it fixes finite resolves to
  // -inf, or a fixed condition resolves to the constant of the opposite truth. All of its cases hold.
  struct EmptyCase {};
  using CaseFix = std::vector<std::pair<Id, bool>>;
  int case_truth(Id c, const CaseFix &fixed);
  Id log2_of(Id x);
  bool positive_multiple(Id x, Id y);
  bool alias_conditions_only(const CaseFix &fixed);
  Id resolve(Id x, const CaseFix &fixed, std::unordered_map<Id, Id> &memo, std::vector<Id> &open,
             size_t &work);
  // ---- Finiteness in a case (the chain lemmas of merge_by_finiteness_chain only) ---------------------
  // Set only while a chain lemma is decided (FlagScope); no other case analysis reads it.
  bool finite_cases = false;
  // The nodes the current case fixes finite; recomputed from the fixed truths by all_cases.
  std::unordered_set<Id> case_finite;
  void collect_case_finite(const CaseFix &fixed);
  Id finite_view(Id v);
  Id nearest_open(const std::vector<Id> &roots, const std::vector<Id> &open);
  // Whether `holds` accepts every case of the conditions met while resolving `roots`: the roots are
  // resolved under the current case; when `holds` rejects and an open condition remains, the first
  // one met (operands before their Select, so one with no open Select inside) is fixed both ways.
  // At most case_variable_limit splits, so at most 2^case_variable_limit cases. Exact: every input
  // falls into one case, and in that case each root equals its resolved value.
  // Roots listed in `conditions` are themselves split candidates (before the Selects' conditions)
  // while their truth is open.
  // In the chain lemmas (finite_cases) the values the case fixes finite are their finite views
  // (collect_case_finite, resolve), and after the open roots of `conditions` the open condition nearest
  // to a resolved root is split first (nearest_open); exact for any choice of the split condition.
  template <class Holds>
  bool all_cases(const std::vector<Id> &roots, Holds &&holds, CaseFix &fixed, size_t &cases,
                 const std::vector<size_t> &conditions = {}) {
    if (++cases > (size_t(1) << (case_variable_limit + 1))) { sentryward::work_bounds::Hit(); throw CaseMiss{}; }
    if (finite_cases) collect_case_finite(fixed);
    std::unordered_map<Id, Id> memo; std::vector<Id> open; size_t work = 0;
    std::vector<Id> resolved;
    try {
      for (Id r : roots) resolved.push_back(resolve(r, fixed, memo, open, work));
      if (finite_cases)
        for (const auto &[c, truth] : fixed) {
          std::vector<Id> ignored;
          if (const auto v = arena.value(resolve(c, fixed, memo, ignored, work)); v && (*v != 0) != truth) throw EmptyCase{};
        }
      if (holds(resolved, fixed)) return true;
    } catch (const EmptyCase &) {
      ++arena.stats["linear_reduction_chain_empty_cases"];
      return true;
    }
    size_t open_roots = 0;
    for (auto it = conditions.rbegin(); it != conditions.rend(); ++it)
      if (case_truth(resolved[*it], fixed) < 0 && std::find(open.begin(), open.end(), resolved[*it]) == open.end()) {
        open.insert(open.begin(), resolved[*it]); ++open_roots;
      }
    if (open.empty() || fixed.size() >= case_variable_limit) { if (!open.empty()) sentryward::work_bounds::Hit(); return false; }
    const Id variable = finite_cases && open_roots == 0 ? nearest_open(resolved, open) : open.front();
    for (const bool truth : {true, false}) {
      fixed.emplace_back(variable, truth);
      const bool ok = all_cases(roots, holds, fixed, cases, conditions);
      fixed.pop_back();
      if (!ok) return false;
    }
    return true;
  }
  bool raw_exponents_at_most_zero(const std::vector<Id> &exponents, const CaseFix &fixed);
  // x <= 1 on every input, by R's own Select tree: select(c, A, B) is A where c holds and B where it
  // fails, so x <= 1 everywhere when A <= 1 under the path's truths plus (c, true) and B <= 1 under
  // them plus (c, false); a non-Select leaf is decided by at_most_one under the path's truths (each
  // of them holds on every input that reaches the leaf). The conditions inside a leaf (inside an
  // exponent, say) are not split. Exact. At most vote_arm_depth levels, so at most 2^vote_arm_depth
  // leaves.
  static constexpr size_t vote_arm_depth = 6;
  bool at_most_one_by_arms(Id x, CaseFix &path, size_t &leaves);
  bool maximum_dominates(Id upper, Id lower);
  bool at_most_one(Id x, const CaseFix &fixed);
  // (X, v): wherever the proved Sum X of an alias (X = C * T) is nonzero, v is finite: T != 0 makes some
  // premise P_i of T's support hold (LinearReductionPattern::support_premises), and every P_i gives [v != -inf]
  // (LinearReductionPattern::chain_lemma). Filled by LinearReductionPattern::prepare_support_finite.
  std::vector<std::pair<Id, Id>> support_finite;
  // A reference Call T and an optimized Sum X proved equal to C * T with C finite and positive:
  // comparisons of T (or of a positive multiple of T) with 0 have the truth of X's comparison.
  // Each entry: Call -> (X, C) with X = C * Call.
  std::unordered_map<Id, std::pair<Id, Id>> atom_aliases;
  // Light case mode: the second exact attempt of an output check after the ordinary one declined
  // (light_attempt). It decides comparisons of aliased Calls, their positive multiples and their proved
  // Sums by each other's truth, decides [x <= 0] and [x > 0] of a finite nonnegative x by [x == 0], keeps
  // a finite unbounded value Max as an atom, uses a proved Sum unrebuilt where only alias conditions are
  // fixed, and admits reduction atoms with a finite residual (residual_atoms). The ordinary attempt
  // is not affected; the light one has the same budgets.
  bool light_cases = false;
};

// The any-of vote readers over one case analysis (LinearReductionPattern's own, or a fresh one).
struct VoteReadings {
  CaseAnalysis &engine;
  Arena &arena;
  explicit VoteReadings(CaseAnalysis &cases) : engine(cases), arena(cases.arena) {}
  // ---- Any-of votes read through 0/1 values -----------------------------------------------------
  // The scalar fold gives vote.sync.any as Fold(Max, initial = own, body = the k-th lane's
  // predicate) over the lane index, possibly as a chain of pieces through the initial (a single lane
  // m as BitOr(acc, p_m), imported as 1 - (1 - acc)(1 - p_m)); the issuing lane's own predicate is
  // the innermost initial. The readers below collect the comparisons [x < 1] that a vote's value
  // forces false, without reading any Fold body. Every value they accept is a 0/1 value (finite,
  // bounds within [0, 1], integer known bits: Arena::boolean_node), so each of its forms below is exact:
  //   zero_forces(v): v = 0 makes every collected comparison false.
  //     - a comparison c: c = 0 is c false; [x < 1] adds x (no other comparison adds anything);
  //       [w != 0], [w > 0] and [w >= 1] of a 0/1 value w are w itself (c = 0 is w = 0);
  //     - 1 - u: v = 0 is u = 1 (one_forces(u));
  //     - a Max fold max(s, e(0), ..., e(n-1)): v >= s >= 0 for every n >= 0, so v = 0 gives s = 0
  //       (zero_forces(s)); the body e is not read.
  //   one_forces(u): u = 1 makes every collected comparison false.
  //     - a product 1 * f_1 * ... * f_k of 0/1 factors: it is 1 only when every f_j is 1
  //       (one_forces(f_j));
  //     - 1 - v: u = 1 is v = 0 (zero_forces(v));
  //     - [w == 0], [w <= 0] and [w < 1] of a 0/1 value w: u = 1 is w = 0 (zero_forces(w)).
  // At most vote_read_limit nodes per reading; beyond it the reading declines.
  static constexpr size_t vote_read_limit = 4096;
  Id complement_of(Id x) const;
  Id boolean_comparison_operand(Id x, bool &negated);
  bool zero_forces(Id v, std::vector<Id> &members, size_t &work);
  bool one_forces(Id u, std::vector<Id> &members, size_t &work);
  bool zero_forces_value(Id v, std::vector<Id> &members, size_t &work);
  bool one_forces_value(Id u, std::vector<Id> &members, size_t &work);
  Id vote_rescale_arm(Id node);
  std::optional<std::pair<size_t, std::vector<Id>>> chain_vote(Id p);
  Id vote_rescale_reading(const std::vector<Id> &args, size_t quiet, const std::vector<Id> &members,
                          bool zero_one_reading);
};

} // namespace rg
