#include "checker.hpp"
#include "importer.hpp"
#include "fixed_input_context.hpp"
#include "welford_pattern.hpp"
#include "online_softmax_pattern.hpp"
#include "linear_reduction_pattern.hpp"
#include "exact_proof_reuse.hpp"
#include "finite_state_reuse.hpp"
#include "unary_reduction_composition.hpp"
#include "max_reduction_tree.hpp"
#include "comparison.hpp"
#include "context_report.hpp"
#include "caller_context.hpp"
#include "affine_output_dispatch.hpp"
#include "rank_selection.hpp"
#include "finite_bilinear_projection.hpp"
#include "common_shell.hpp"
#include "output_guard_split.hpp"
#include "conditional_select.hpp"
#include "family_report.hpp"
#include "injective_select_chain.hpp"
#include "output_chain_split.hpp"
#include "shared_normaliser.hpp"
#include "concatenated_source_split.hpp"
#include "nan_sites.hpp"
#include "comparison_memory.hpp"
#include "counterexample_probe.hpp"
#include "saturating_split_sums.hpp"
#include "positive_guard_partial.hpp"
#include "branch_premises.hpp"
#include "exclusive_arms.hpp"
#include <sys/resource.h>
#include <numeric>
#include <bit>
#include "sentryward/support/heap.h"
using namespace rg;
namespace {
// Adds the numeric leaves of `part` to those of `total` (the per-segment EP profile); a leaf
// absent from `total` is copied, a non-numeric leaf keeps its first value. O(size of part).
void add_numeric(J &total, const J &part) {
  if (total.is_null()) { total = part; return; }
  if (total.is_object() && part.is_object()) {
    for (auto it = part.begin(); it != part.end(); ++it) add_numeric(total[it.key()], it.value());
    return;
  }
  if (total.is_number_unsigned() && part.is_number_unsigned())
    total = total.get<uint64_t>() + part.get<uint64_t>();
  else if (total.is_number_integer() && part.is_number_integer())
    total = total.get<int64_t>() + part.get<int64_t>();
  else if (total.is_number() && part.is_number())
    total = total.get<double>() + part.get<double>();
}
// The premise and context usage of one comparison segment, carried into the next segment's
// rebuilt context so that the final report lists every premise any segment applied. Fixed-input
// indices and predicate ids are those of the rebuilt context: every segment builds its context
// from the same inputs by the same steps in a fresh Arena, so they denote the same premises.
struct ContextUsage {
  std::set<std::tuple<std::string, std::string, std::string>> contract_reads;
  std::unordered_set<Id> applied_predicates;
  std::vector<size_t> reference_fixed_inputs, kernel_fixed_inputs;
  PreparedScopedPredicates::Usage scoped;
  void take(const PreparedContext &context) {
    contract_reads = context.contract.applied;
    applied_predicates = context.applied_predicates;
    reference_fixed_inputs = context.reference_fixed_inputs;
    kernel_fixed_inputs = context.kernel_fixed_inputs;
    scoped = context.scoped_predicates.usage();
  }
  void give(PreparedContext &context) const {
    context.contract.applied.insert(contract_reads.begin(), contract_reads.end());
    context.applied_predicates.insert(applied_predicates.begin(), applied_predicates.end());
    for (size_t index : reference_fixed_inputs)
      if (index < context.fixed_input_used_by_reference.size() && !context.fixed_input_used_by_reference[index]) {
        context.fixed_input_used_by_reference[index] = true;
        context.reference_fixed_inputs.push_back(index);
      }
    for (size_t index : kernel_fixed_inputs)
      if (index < context.fixed_input_used_by_kernel.size() && !context.fixed_input_used_by_kernel[index]) {
        context.fixed_input_used_by_kernel[index] = true;
        context.kernel_fixed_inputs.push_back(index);
      }
    context.scoped_predicates.restore(scoped);
  }
};
// Scale objects of a side that the NaN case split would cover, with their format: the objects
// of its typed E8M0 reads and UE4M3 reads (the kernel's block-scale operands, "e8m0" / "e4m3"),
// of the reference decode idiom Select(byte == 255, NaN, x) ("e8m0") and of
// Select((byte & 127) == 127, NaN, x) ("e4m3") on an initial byte. An object seen with two
// formats is marked "" (not split). O(raw nodes).
void scale_decode_objects(const Document &d, const J &side, std::map<std::string, std::string> &objects) {
  const auto add = [&](const std::string &raw, const char *format) {
    auto [it, inserted] = objects.emplace(mapped_name(side, "allocations", raw), format);
    if (!inserted && it->second != format) it->second.clear();
  };
  const auto initial_byte = [&](const Edge &e) -> const RawNode * {
    const auto &byte = d.nodes.at(e.node);
    return (byte.kind == "InitialCell" || byte.kind == "InputValue") && byte.type == "u8" ? &byte : nullptr;
  };
  const auto constant = [&](const Edge &e, const char *value) {
    const auto &c = d.nodes.at(e.node);
    return c.kind == "Constant" && c.name == value;
  };
  for (const auto &n : d.nodes) {
    if ((n.kind == "InputValue" || n.kind == "InitialCell") && (n.type == "e8m0" || n.type == "ue8m0"))
      add(n.name, "e8m0");
    if ((n.kind == "InputValue" || n.kind == "InitialCell") && n.type == "ue4m3") add(n.name, "e4m3");
    if (n.kind != "Operation" || n.name != "Select" || n.operands.size() != 3) continue;
    const auto &arm = d.nodes.at(n.operands[1].node);
    if (arm.kind != "Constant" || (arm.name != "nan" && arm.name != "NaN" && arm.name != "-nan")) continue;
    const auto &test = d.nodes.at(n.operands[0].node);
    if (test.kind != "Operation" || test.name != "Equal" || test.operands.size() != 2) continue;
    for (unsigned side_index = 0; side_index < 2; ++side_index) {
      const auto &operand = test.operands[side_index];
      if (const auto *byte = initial_byte(operand)) { add(byte->name, "e8m0"); continue; }
      const auto &mask = d.nodes.at(operand.node);
      if (!constant(test.operands[1 - side_index], "127") || mask.kind != "Operation" || mask.name != "BitAnd" ||
          mask.operands.size() != 2)
        continue;
      for (unsigned j = 0; j < 2; ++j)
        if (const auto *byte = initial_byte(mask.operands[j]); byte && constant(mask.operands[1 - j], "127"))
          add(byte->name, "e4m3");
    }
  }
}
// A comparison c and select(c, 1, 0) are equal values (c is 0 or 1), e.g. the reference's bool-to-number
// keep.to(float32) / keep.to(uint8) and the kernel's selp 1.0, 0.0 (or selp.u16 1, 0) on the same predicate.
// Checked only for families every other route left unproved, so the canonical forms the other routes
// match (tournament and argmax Selects) keep their Select. Exact. O(1).
bool comparison_selection_pair(const rg::Arena &a, rg::Id s, rg::Id c) {
  const auto &n = a.nodes[s];
  return a.nodes[c].op == "compare" && n.op == "select" && n.args.size() == 3 && n.args[0] == c &&
         n.args[1] == a.one && n.args[2] == a.zero;
}
// The time since `begin`, in seconds.
struct Elapsed {
  std::chrono::steady_clock::time_point begin;
  double operator()() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  }
};
// Adds n to the count of `key` in a per-method tally (a missing key counts 0).
template <class N = int> void tally(J &methods, const std::string &key, N n = 1) {
  methods[key] = methods.value(key, 0) + n;
}
// The proofs prove_pair tries on one pair, in this order; a complete linear reduction proof is always last.
enum class PairSteps { linear, exact_linear, exact_softmax_linear };
// The result of prove_pair: the method that proved the pair, else the declines of the proofs tried.
struct PairProof {
  enum Method { none, exact, softmax, reduction } method = none;
  J receipt;                      // the online softmax or linear reduction receipt
  std::string softmax_decline;    // the online softmax's last failure, when it was tried and declined
  std::string reduction_decline;  // the linear reduction's last failure, when it was tried and declined
  explicit operator bool() const { return method != none; }
  // The proof's record: "exact_normal_form", or the receipt.
  J then() const { return method == exact ? J("exact_normal_form") : receipt; }
};
// One pair (expected, optimized) proved by the exact normal form, the online softmax certificate
// (OnlineSoftmaxPattern) and a complete linear reduction proof (LinearReductionPattern), as `steps`
// selects. A proof object is built only after the proofs before it declined, in this order (their
// constructors and proofs intern nodes). O(the proofs tried).
PairProof prove_pair(Checker &checker, Id reference, Id kernel, PairSteps steps = PairSteps::exact_linear) {
  PairProof result;
  if (steps != PairSteps::linear && checker.scalar.equal(reference, kernel)) {
    result.method = PairProof::exact;
    return result;
  }
  if (steps == PairSteps::exact_softmax_linear) {
    OnlineSoftmaxPattern online(checker);
    if (auto proof = online.prove(reference, kernel)) {
      result.method = PairProof::softmax;
      result.receipt = {{"method", "online_softmax"}, {"common_scale", checker.arena.render(proof->common_scale, 6)}};
      return result;
    }
    result.softmax_decline = online.last_failure;
  }
  LinearReductionPattern linear(checker);
  if (auto proof = linear.prove(reference, kernel)) {
    result.method = PairProof::reduction;
    result.receipt = std::move(proof->receipt);
    return result;
  }
  result.reduction_decline = linear.last_failure;
  return result;
}
// Rule (reductions after the max-tree rewrite). The max-tree route
// replaces each kernel tree proved equal to a Max reduction Call C by C (an exact equality) and then compares the
// rewritten value with the reference by the exact normal form only. A log-sum-exp output whose maximum is such a tree
// also needs its sum closed: the reference is c M + log(exp2(-c' M) D) with D a Sum Call, the kernel's value c T +
// log(sum of explicit weights at T), T the tree. Once T is C, the linear-reduction proof (its complete
// reductions under non-linear operators: each complete Sum inside the log becomes k * D) or the online-softmax
// certificate may close it. Here they run on the rewritten value of the extended scope only, after the exact comparison
// of that value declined (monotone: the max-tree route's base scope and its exact comparison first). Each step is an
// exact proof of the same pair (reference, rewritten value), and the rewritten value equals the kernel's
// value. Cost: per family whose extended rewrite changed the value and did not compare equal, at most two rounds of
// (online-softmax attempt, linear-reduction proof), the second after one equality-arms elimination and normalization of
// both values.
bool max_tree_then_reductions(Checker &checker, Id reference, Id rewritten, const MaxReductionTree &trees,
                              J &row, bool &equal, Id &kernel) {
  Arena &a = checker.arena;
  J declines = J::object();
  // The proofs of one pair, in order: online softmax, then linear reduction. The receipt of the first that
  // proves, or null.
  const auto attempt = [&](Id ref, Id opt, const std::string &prefix) -> J {
    {
      OnlineSoftmaxPattern online(checker);
      if (auto proof = online.prove(ref, opt))
        return {{"method", proof->logarithmic ? "online_softmax_log_mass_certificate" : "online_softmax_common_scale_certificate"},
                {"common_scale", a.render(proof->common_scale, 6)}};
      if (!online.last_failure.empty()) declines[prefix + "online_softmax"] = online.last_failure;
    }
    {
      LinearReductionPattern linear(checker);
      if (auto proof = linear.prove(ref, opt)) return proof->receipt;
      if (!linear.last_failure.empty()) declines[prefix + "linear_reduction"] = linear.last_failure;
    }
    return J();
  };
  J then = attempt(reference, rewritten, "");
  Id proved = rewritten;
  // Then the conditional-select route's equality-arms elimination (the comparison's candidate after the base routes,
  // here on the rewritten value): selects whose arms agree under their condition (a rescale (m == m') ? 1/2 :
  // exp2(m - m') / 2) replaced by an arm on both sides, both normalized again, the exact normal form and the three
  // proofs above. Each step an exact rewrite of the same pair.
  if (then.is_null()) {
    try {
      ConditionalSelect selects(checker, true);
      const Id e0 = selects.eliminate(reference), o0 = selects.eliminate(rewritten);
      if (e0 != reference || o0 != rewritten) {
        const Id e = checker.normalize(e0, true), o = checker.normalize(o0);
        if (checker.scalar.equal(e, o)) then = {{"method", "exact_normal_form"}};
        else then = attempt(e, o, "equality_arms_");
        if (!then.is_null()) { then["after"] = "selects_with_arms_equal_under_their_condition"; proved = o; }
      }
    } catch (const Unsupported &) {
      declines["equality_arms"] = "unsupported_rewritten_normalization";
    }
  }
  if (then.is_null()) {
    ++a.stats["max_reduction_tree_then_reduction_declines"];
    if (!declines.empty()) row["max_reduction_tree_then_declines"] = std::move(declines);
    return false;
  }
  ++a.stats["max_reduction_tree_then_reduction_proofs"];
  equal = true;
  kernel = proved;
  row["max_reduction_tree_proof"] = trees.last_receipt;
  row["max_reduction_tree_proof"]["rule_scope"] = "extended";
  row["max_reduction_tree_proof"]["then"] = std::move(then);
  return true;
}
// The state of one output family's comparison, shared by the routes (SegmentRoutes) that try it in turn.
struct FamilyState {
  size_t j;                 // the family's index in the mapping's output tensors
  const J &out, &reference_family, &kernel_family;  // its mapping entry and the reference and kernel output families
  // Every route, or (a family queued for them alone, see rg::compare) the output point cases only.
  bool all_routes;
  Id reference_value = invalid, kernel_value = invalid;    // the imported values
  Id reference_body = invalid, kernel_body = invalid;      // the values after the affine-state and sealed-state rewrites
  Id reference_normal = invalid, kernel_normal = invalid;  // the normalized values the routes compare
  Id unrewritten_kernel_normal = invalid;  // kernel_normal before the unary reduction composition
  Id point_reference = invalid, point_kernel = invalid;    // the point instance the point cases declined on
  Id max_tree_kernel_normal = invalid;  // the max-tree route's rewritten kernel value, when not proved
  // The conditional-select route's base candidate (compared before its equality-arms candidate).
  Id conditional_base_reference = invalid, conditional_base_kernel = invalid;
  bool template_equal = false, state_abstracted = false, equal = false, partial_equal = false;
};
// The routes of one comparison segment, tried in turn on each family (rg::compare). It refers to the
// segment's route objects and comparison state, all owned by rg::compare; each member function is one
// route (its proofs, normalizations, node creations and statistics in a fixed order, which fixes the Arena ids).
struct SegmentRoutes {
  const ComparisonOptions &options;
  const Elapsed &elapsed;
  std::string &phase;            // the stage reported when the comparison is blocked
  J &row;                        // the current family's report row
  J &report;                     // the comparison's report
  size_t round;                  // the comparison round of this segment
  size_t &point_case_declines;   // families whose output point cases declined (rg::compare)
  std::uint64_t &point_hits;     // hits at the output point-case route's two bound sites (rg::compare)
  Arena &arena;
  Checker &checker;
  Importer &reference_side, &kernel_side;
  const InputContract &contract;
  const std::map<std::string, std::string> &nan_case;
  FiniteStateReuse &piece_equalities;
  UnaryReductionComposition &unary_reductions;
  MaxReductionTree &max_trees_base, &max_trees, &case_trees_base, &case_trees;
  WelfordPatternPass::BoundaryCache &welford_boundaries;
  AffineOutputDispatch &affine_outputs;
  FiniteBilinearProjection &bilinear;
  OutputGuardSplit &guard_split;
  ConditionalSelect &conditional_selects, &conditional_selects_equality;
  ConcatenatedSourceSplit &concatenated_sources;
  InjectiveSelectChains &injective_chains;
  OutputChainSplit &chain_split;
  ExactProofReuse &proved_equalities;

  // A hit at one of the output point-case route's two bound sites (see rg::compare).
  void point_case_hit(const std::source_location site = std::source_location::current()) {
    sentryward::work_bounds::Hit(site);
    ++point_hits;
  }
  // Runs fn as the stage `name` and records its seconds in the row.
  template <class F> Id stage(const char *name, F fn) {
    phase = name;
    double start = elapsed();
    Id n = fn();
    row[name] = elapsed() - start;
    return n;
  }
  // A point-only family imports its whole values only when its point cases prove it, or for its
  // report when no point instance was compared (rg::compare): the point cases import their own instances.
  // Left before right, as two statements: a fixed import order (the two
  // arguments of one call have no specified evaluation order, and the import order fixes the
  // Arena's node ids, which order canonical forms and the bounded searches).
  std::pair<Id, Id> import_family(const FamilyState &f) {
    const Id left = stage("left_import_s", [&] { return reference_side.family(f.reference_family); });
    const Id right = stage("right_import_s", [&] { return kernel_side.family(f.kernel_family, reference_side.family_type(f.reference_family)); });
    return std::pair(left, right);
  }
  Id use_sealed_state(FamilyState &f, Id body, bool reference) {
    if (!piece_equalities.has_sealed_schema()) return body;
    double start = elapsed();
    auto rewritten = reference ? piece_equalities.abstract_reference(body)
                               : piece_equalities.abstract_kernel(body);
    row["piece_union_reuse_s"] = row.value("piece_union_reuse_s", 0.0) + elapsed() - start;
    f.state_abstracted |= rewritten && *rewritten != body;
    return rewritten.value_or(body);
  }
  // The kernel's quantized output scalar y of cvt.rn.satfinite.e4m3 is imported as clamp(y, -448, 448)
  // for every route (Importer::packed_output); no route applies that clamp itself.
  void parametric_state(FamilyState &f) {
    double template_start = elapsed();
    const auto template_attempts = arena.stats["parametric_state_attempts"];
    f.template_equal = f.all_routes && piece_equalities.prove_instance(f.reference_value, f.kernel_value);
    // Preserve the theorem decline even if a later family times out. At
    // most one attempt per group; do not rebuild this receipt per output.
    if (arena.stats["parametric_state_attempts"] != template_attempts)
      report["piece_union"] = piece_equalities.report();
    row["parametric_state_s"] = elapsed() - template_start;
    if (f.template_equal) row["parametric_state_proof"] =
        "formal-domain theorem; both complete bodies checked as capture-free instances";
  }
  void affine_state_pattern(FamilyState &f) {
    phase = "affine_state_pattern";
    double start = elapsed();
    try {
      Id projection_read=invalid,projection_axis=invalid;
      bool finite_sum_scope=false;
      if (auto proof = affine_outputs.rewrite(f.reference_value)) {
        f.reference_body = proof->replacement;
        row["affine_state_proof"] = proof->receipt;
        projection_read=proof->projection_read;projection_axis=proof->projection_axis;
        finite_sum_scope=true;
      } else if (!affine_outputs.last_failure.empty()) row["affine_state_decline"] = affine_outputs.last_failure;
      // Finite-sum identities do not need a recurrence or an orientation
      // descriptor. A unique verified descriptor enables Fubini only; no
      // descriptor means ordinary exact Sum simplification, not guessing.
      // Reuse the dispatcher's bounded root classification; do not send
      // unrelated scalar-output DAGs through a fresh optional traversal.
      finite_sum_scope |= affine_outputs.has_projection_sum();
      if(finite_sum_scope) {
        if (auto projected = bilinear.rewrite(f.reference_body, projection_read, projection_axis)) {
          f.reference_body = projected->replacement;
          row["reference_bilinear_proof"] = projected->receipt;
        } else if (!bilinear.last_failure.empty()) row["reference_bilinear_decline"] = bilinear.last_failure;
        if (auto projected = bilinear.rewrite(f.kernel_body, projection_read, projection_axis)) {
          f.kernel_body = projected->replacement;
          row["optimized_bilinear_proof"] = projected->receipt;
        } else if (!bilinear.last_failure.empty()) row["optimized_bilinear_decline"] = bilinear.last_failure;
      }
    } catch (const Unsupported &e) {
      // Optional theorem discovery cannot turn a pair that is otherwise supported
      // into a translation blocker. Completed local rewrites are identities.
      row["affine_state_decline"] = e.what();
      row.erase("affine_state_proof");
      row.erase("reference_bilinear_proof"); row.erase("optimized_bilinear_proof");
      f.reference_body = f.reference_value; f.kernel_body = f.kernel_value;
    }
    row["affine_state_pattern_s"] = elapsed() - start;
  }
  bool compose_state_output(Id reference, Id kernel) {
    if (checker.scalar.equal(reference, kernel)) return true;
    if (auto reduced = unary_reductions.rewrite(reference, kernel);
        reduced && *reduced != kernel) {
      row["piece_union_boundary_proof"] = unary_reductions.last_receipt;
      kernel = checker.normalize(*reduced);
      if (checker.scalar.equal(reference, kernel)) return true;
    }
    const auto proof = prove_pair(checker, reference, kernel, PairSteps::linear);
    if (proof) {
      row["piece_union_reduction_proof"] = proof.receipt;
      return true;
    }
    row["piece_union_decline"] = proof.reduction_decline;
    return false;
  }
  // Rule (shared per-row terms of a normaliser, shared_normaliser.hpp): the kernel's per-row values inside
  // its normaliser are replaced by the reference Call they were proved equal to; the rewritten value must then
  // be proved by the exact normal form, unary congruence or a complete linear reduction. Otherwise nothing
  // changes for the routes below.
  void shared_normaliser(FamilyState &f) {
    phase = "shared_normaliser";
    const double start = elapsed();
    try {
      SharedNormaliser shared(checker);
      const auto rewritten = shared.rewrite(f.reference_normal, f.kernel_normal);
      // The family's own reference vocabulary again (the rule may have normalized the Call's instances).
      if (shared.attempted) f.reference_normal = checker.normalize(f.reference_body, true);
      if (rewritten) {
        const Id candidate = checker.normalize(*rewritten);
        J then;
        bool proved = checker.scalar.equal(f.reference_normal, candidate);
        if (proved) then = "exact_normal_form";
        if (!proved) {
          if (const auto reduced = unary_reductions.rewrite(f.reference_normal, candidate); reduced && *reduced != candidate &&
              checker.scalar.equal(f.reference_normal, checker.normalize(*reduced))) {
            proved = true; then = unary_reductions.last_receipt;
          }
        }
        if (!proved) {
          auto proof = prove_pair(checker, f.reference_normal, candidate, PairSteps::linear);
          if (proof) { proved = true; then = std::move(proof.receipt); }
          else shared.receipt["then_decline"] = proof.reduction_decline;
        }
        if (proved) {
          f.equal = true;
          ++arena.stats["shared_normaliser_proofs"];
          shared.receipt["then"] = std::move(then);
          row["shared_normaliser_proof"] = shared.receipt;
        } else row["shared_normaliser_decline"] = shared.receipt;
      } else if (shared.last_failure == "row_term_not_proved" || shared.last_failure == "candidate_bound")
        row["shared_normaliser_decline"] = shared.last_failure;
    } catch (const Unsupported &) {
      row["shared_normaliser_decline"] = "unsupported";
      f.reference_normal = checker.normalize(f.reference_body, true);
    }
    row["shared_normaliser_s"] = elapsed() - start;
  }
  // Rule (exclusive injective select arms, injective_select_chain.hpp): only with a declared
  // injective input object; the reordered chains replace nothing unless they prove the family.
  void injective_select_chains(FamilyState &f) {
    phase = "injective_select_chains";
    const double start = elapsed();
    auto &chains = injective_chains;
    chains.reset();
    const Id cl = chains.canonical(f.reference_normal), cr = chains.canonical(f.kernel_normal);
    if ((cl != f.reference_normal || cr != f.kernel_normal) && checker.scalar.equal(cl, cr)) {
      f.equal = true;
      ++arena.stats["injective_select_chain_proofs"];
      row["injective_select_chain_proof"] = {{"premise", "input_contract injective"},
          {"objects", chains.objects}, {"exclusive_runs", chains.runs}, {"arms", chains.arms},
          {"moved_arms", chains.moved}};
    }
    // Rule (an exclusive chain is the sum of its arms, InjectiveSelectChains::exclusive_sum):
    // the kernel's chain of scattered stores over a zero cell against a reference masked sum. The sum is
    // normalized and proved by the exact normal form or a complete linear reduction.
    if (!f.equal)
      if (const auto sum = chains.exclusive_sum(f.kernel_normal)) {
        try {
          const Id kernel = checker.normalize(*sum);
          J proof = {{"premise", "input_contract injective / injective_rows"}, {"objects", chains.objects},
                     {"method", "exclusive_chain_as_sum_of_arms"}};
          if (const auto pair = prove_pair(checker, f.reference_normal, kernel)) { f.equal = true; proof["then"] = pair.then(); }
          else row["injective_exclusive_sum_decline"] = pair.reduction_decline;
          // Rule (exclusive_arms.hpp): the reference's masked-sum Call member by member against the arms.
          if (!f.equal)
            if (const auto arms = chains.exclusive_arms(f.kernel_normal)) {
              ExclusiveArms pairs(checker);
              if (auto receipt = pairs.prove(f.reference_normal, *arms)) { f.equal = true; proof["then"] = std::move(*receipt); }
              else row["injective_exclusive_arms_decline"] = pairs.last_failure;
            }
          if (f.equal) {
            ++arena.stats["injective_exclusive_sum_proofs"];
            row["injective_select_chain_proof"] = std::move(proof);
          }
        } catch (const Unsupported &) {
          row["injective_exclusive_sum_decline"] = "unsupported_normalization";
        }
      }
    row["injective_select_chain_s"] = elapsed() - start;
  }
  // The normalized values after the sealed-state abstraction (use_sealed_state).
  void abstracted_state_output(FamilyState &f) {
    phase = "piece_union_reuse";
    double start = elapsed();
    try { f.equal = compose_state_output(f.reference_normal, f.kernel_normal); }
    catch (const Unsupported &) { ++arena.stats["piece_union_normalization_declines"]; }
    row["piece_union_reuse_s"] = row.value("piece_union_reuse_s", 0.0) + elapsed() - start;
  }
  // Unary congruence needs a complete argument reduction proof, not a
  // prior state-output abstraction. Apply the general theorem
  // equally to ordinary projected numerical outputs.
  void unary_reduction_composition(FamilyState &f) {
    phase="unary_reduction_composition";
    const auto start=elapsed();
    f.unrewritten_kernel_normal=f.kernel_normal;
    if(auto reduced=unary_reductions.rewrite(f.reference_normal,f.kernel_normal);reduced && *reduced!=f.kernel_normal) {
      f.kernel_normal=checker.normalize(*reduced);
      f.equal=checker.scalar.equal(f.reference_normal,f.kernel_normal);
      row["unary_reduction_proof"]=unary_reductions.last_receipt;
    } else if(!unary_reductions.last_failure.empty()) {
      row["unary_reduction_decline"]=unary_reductions.last_failure;
    }
    row["unary_reduction_s"]=elapsed()-start;
  }
  void state_pattern(FamilyState &f) {
    phase = "state_pattern";
    double start = elapsed();
    WelfordPatternPass welford(reference_side, kernel_side, &checker.scalar);
    if (welford.prove(f.reference_family, f.kernel_family, f.reference_value, f.kernel_value)) {
      f.equal = true;
      row["state_pattern_proof"] = welford.receipt;
    } else {
      OnlineSoftmaxPattern online(checker);
      if (auto proof = online.prove(f.reference_normal, f.kernel_normal)) {
        f.equal = true;
        if (proof->logarithmic) row["state_pattern_proof"] = {
            {"method", "online_softmax_log_mass_certificate"},
            {"denominator_spec", proof->denominator_spec},
            {"common_scale", arena.render(proof->common_scale, 6)},
            {"pivot", arena.render(proof->pivot, 6)},
            {"pivot_basis", proof->base2_pivot ? "base2" : "natural"},
            {"coverage", "exact_uniform_weighted_mass_with_certified_common_scale"},
            {"visited_nodes", proof->visited_nodes},
            {"contribution_pieces", proof->contribution_pieces}};
        else row["state_pattern_proof"] = {
            {"method", "online_softmax_common_scale_certificate"},
            {"numerator_spec", proof->numerator_spec},
            {"denominator_spec", proof->denominator_spec},
            {"common_scale", arena.render(proof->common_scale, 6)},
            {"coverage", "exact_uniform_weighted_coverage_and_equal_total_scales"},
            {"visited_nodes", proof->visited_nodes},
            {"contribution_pieces", proof->contribution_pieces}};
      } else if (!online.last_failure.empty()) {
        row["online_softmax_decline"] = online.last_failure;
      }
    }
    if (!f.equal) {
      if (const auto proof = prove_pair(checker, f.reference_normal, f.kernel_normal, PairSteps::linear)) {
        f.equal = true;
        row["state_pattern_proof"] = proof.receipt;
      } else if (!proof.reduction_decline.empty()) {
        row["linear_reduction_decline"] = proof.reduction_decline;
      }
    }
    // Rule (Welford boundary congruence, WelfordPatternPass::boundaries): the kernel's rsqrt / sqrt
    // nodes whose arguments a Welford certificate proves equal to a reference variance projection
    // of this family are replaced by that projection, then the exact normal form and the linear
    // reduction proof are tried on the rewritten value.
    if (!f.equal) {
      WelfordPatternPass welford(reference_side, kernel_side, &checker.scalar);
      const auto proved = welford.boundaries(f.reference_family, f.kernel_family, f.kernel_value, welford_boundaries);
      if (!proved.empty()) {
        try {
          const Id composed = checker.normalize(WelfordPatternPass::substitute(checker, f.kernel_value, proved));
          const auto proof = prove_pair(checker, f.reference_normal, composed);
          f.equal = bool(proof);
          if (proof.method == PairProof::reduction) row["composed_reduction_proof"] = proof.receipt;
          if (f.equal) row["state_pattern_proof"] = {{"method", "welford_boundary_congruence"},
              {"boundaries", proved.size()}, {"certificate", welford.receipt}};
        } catch (const Unsupported &) {
          row["welford_boundary_decline"] = "unsupported_normalized_replacement";
        }
      }
    }
    // Rule (route on the value before the unary composition): the unary reduction composition above
    // replaces closed arguments of unary nodes by their Calls, an identity, so the optimized value it
    // returns equals the one it was given. Where the reduction proof declines on the rewritten value,
    // it is tried once more on the value as it was (the row-parametric closure, for one, needs the
    // explicit row sums the rewrite has replaced). Exact: either value proves the same equality.
    if (!f.equal && f.unrewritten_kernel_normal != invalid && f.unrewritten_kernel_normal != f.kernel_normal) {
      if (auto proof = prove_pair(checker, f.reference_normal, f.unrewritten_kernel_normal, PairSteps::linear)) {
        f.equal = true;
        proof.receipt["on_value_before_unary_composition"] = true;
        row["state_pattern_proof"] = proof.receipt;
        ++arena.stats["state_pattern_unrewritten_value_proofs"];
      }
    }
    row["state_pattern_s"] = elapsed() - start;
  }
  // The imported values with the proved pieces abstracted (FiniteStateReuse), when nothing was abstracted before.
  void piece_union_reuse(FamilyState &f) {
    phase = "piece_union_reuse";
    double start = elapsed();
    auto abstract_left = piece_equalities.abstract_reference(f.reference_value);
    auto abstract_right = piece_equalities.abstract_kernel(f.kernel_value);
    if (abstract_left && abstract_right && (*abstract_left != f.reference_value || *abstract_right != f.kernel_value)) {
      try {
        Id reference = checker.normalize(*abstract_left, true);
        Id composed = checker.normalize(*abstract_right);
        f.equal = compose_state_output(reference, composed);
        if (f.equal)
          row["piece_union_proof"] = "complete proved pieces; exact finite-domain coverage; shared defined state; complete outer equality";
      } catch (const Unsupported &) {
        ++arena.stats["piece_union_normalization_declines"];
      }
      // Keep later fallback recognition in the original reference vocabulary.
      if (!f.equal) checker.normalize(f.reference_value, true);
    }
    row["piece_union_reuse_s"] = elapsed() - start;
  }
  // Exact proof reuse (ExactProofReuse): the equalities proved so far substituted on both sides.
  void proof_reuse(FamilyState &f) {
    phase = "proof_reuse";
    double start = elapsed();
    auto reduced = proved_equalities.rewrite(f.kernel_normal);
    auto reference = proved_equalities.rewrite(f.reference_normal);
    if (reduced && reference && (*reduced != f.kernel_normal || *reference != f.reference_normal)) {
      try {
      Id composed = checker.normalize(*reduced);
      Id wanted = checker.normalize(*reference);
      f.equal = checker.scalar.equal(composed, wanted);
      if (!f.equal) {
        if (const auto proof = prove_pair(checker, wanted, composed, PairSteps::linear)) {
          f.equal = true;
          row["composed_reduction_proof"] = proof.receipt;
        }
      }
      if (f.equal) row["exact_proof_reuse"] = "complete output or reduction coverage equalities; exact Arena identities; no parameter generalization";
      } catch (const Unsupported &) {
        row["exact_proof_reuse_decline"] = "unsupported_normalized_replacement";
      }
    }
    row["proof_reuse_s"] = elapsed() - start;
  }
  // An output root the projection stage does not classify may be a
  // shell of outer factors and addends identical on both sides. Retry
  // that stage on the differing inner pair, rebuild the shell around the
  // (equal) replacements and compare again. Only otherwise unproved
  // families take this path.
  void common_shell(FamilyState &f) {
    const auto shell = CommonShell::of(arena, f.reference_value, f.kernel_value);
    if (!shell.peeled()) return;
    phase = "common_shell";
    const double start = elapsed();
    try {
      Id inner_left = shell.left, inner_right = shell.right, read = invalid, axis = invalid;
      bool scope = false;
      if (auto proof = affine_outputs.rewrite(inner_left)) {
        inner_left = proof->replacement; read = proof->projection_read; axis = proof->projection_axis; scope = true;
      }
      scope |= affine_outputs.has_projection_sum();
      if (scope) {
        if (auto projected = bilinear.rewrite(inner_left, read, axis)) inner_left = projected->replacement;
        if (auto projected = bilinear.rewrite(inner_right, read, axis)) inner_right = projected->replacement;
      }
      const Id rebuilt_left = shell.rebuild_left(arena, inner_left), rebuilt_right = shell.rebuild_right(arena, inner_right);
      if (rebuilt_left != f.reference_value || rebuilt_right != f.kernel_value) {
        ++arena.stats["common_shell_rewrites"];
        const Id reference = checker.normalize(rebuilt_left, true), kernel = checker.normalize(rebuilt_right);
        const auto proof = prove_pair(checker, reference, kernel);
        f.equal = bool(proof);
        if (proof.method == PairProof::reduction) row["common_shell_reduction_proof"] = proof.receipt;
        if (f.equal) {
          row["common_shell_proof"] = "identical outer factors and addends; exact projection rewrites of the inner pair";
          f.reference_normal = reference; f.kernel_normal = kernel;
        } else checker.normalize(f.reference_value, true);
      }
    } catch (const Unsupported &) {
      ++arena.stats["common_shell_declines"];
    }
    row["common_shell_s"] = elapsed() - start;
  }
  // Rule (congruent operands, CommonShell::congruent_pairs): both normalized values descended
  // together through products and sums; equal when every remaining operand pair is proved by
  // the exact normal form or a complete linear reduction proof, each pair on its own. Only for
  // families every route above left unproved; the first pair not proved ends the attempt.
  void congruent_operands(FamilyState &f) {
    phase = "congruent_operands";
    const double start = elapsed();
    try {
      std::vector<std::pair<Id, Id>> pairs;
      // Only where both values descend; then with the reference vocabulary of ln (an earlier
      // route may have normalized another value).
      if (CommonShell::congruent_pairs(arena, f.reference_normal, f.kernel_normal, pairs) && !pairs.empty()) {
        if (checker.normalize(f.reference_body, true) == f.reference_normal) {
          J proofs = J::array();
          bool all = true;
          for (const auto &[reference, kernel] : pairs) {
            if (checker.scalar.equal(reference, kernel)) { proofs.push_back("exact_normal_form"); continue; }
            // A comparison and its select(c, 1, 0) (comparison_selection_pair).
            if (comparison_selection_pair(arena, reference, kernel) || comparison_selection_pair(arena, kernel, reference)) {
              ++arena.stats["comparison_selection_obligations"];
              proofs.push_back("comparison_selection");
              continue;
            }
            const auto reduction = prove_pair(checker, reference, kernel, PairSteps::linear);
            if (reduction) {
              proofs.push_back(reduction.receipt.value("method", "linear_reduction"));
              continue;
            }
            all = false;
            row["congruent_operands_decline"] = {{"obligations", pairs.size()}, {"proved_before", proofs.size()},
                                                 {"reason", reduction.reduction_decline}};
            break;
          }
          if (all) {
            f.equal = true;
            ++arena.stats["congruent_operand_proofs"];
            arena.stats["congruent_operand_obligations"] += pairs.size();
            row["congruent_operands_proof"] = {{"method", "congruent_products_and_sums"},
                {"obligations", std::move(proofs)},
                {"coverage", "every operand pair of both values; identical operands need no proof"}};
          }
        }
      }
    } catch (const Unsupported &) {
      row["congruent_operands_decline"] = "unsupported_normalization";
    }
    row["congruent_operands_s"] = elapsed() - start;
  }
  // Rule (saturating split sums, saturating_split_sums.hpp): the kernel value's sums whose saturating split
  // parts cancel (the last part provably never saturates) are rewritten to the split values, Folds regrouped
  // where exact; then the exact normal form or a complete linear reduction proof. Only for families every route
  // above left unproved, and only when the Arena holds a later split stage (Arena::split_stage_clamps).
  void saturating_split_sums(FamilyState &f) {
    phase = "saturating_split_sums";
    const double start = elapsed();
    try {
      SaturatingSplitSums splits(checker);
      const Id rewritten = splits.rewrite(f.kernel_normal);
      if (rewritten != f.kernel_normal) {
        const Id reference = checker.normalize(f.reference_body, true);
        const Id kernel = checker.normalize(rewritten);
        J proof = {{"method", "saturating_split_sums"}, {"sum_rewrites", splits.sum_rewrites},
                   {"fold_regroups", splits.fold_regroups}, {"residue_regroups", splits.residue_splits},
                   {"side_condition", "the last part of each split provably never saturates"}};
        if (const auto pair = prove_pair(checker, reference, kernel)) { f.equal = true; proof["then"] = pair.then(); }
        else row["saturating_split_sums_decline"] = pair.reduction_decline;
        if (f.equal) {
          ++arena.stats["saturating_split_sum_proofs"];
          row["saturating_split_sums_proof"] = std::move(proof);
        }
      } else row["saturating_split_sums_decline"] = splits.last_failure.empty() ? "no_cancelling_split" : splits.last_failure;
    } catch (const Unsupported &) {
      row["saturating_split_sums_decline"] = "unsupported_normalization";
    }
    row["saturating_split_sums_s"] = elapsed() - start;
  }
  // Rule (arm obligations past the first select levels). The routes below split a
  // pair of selects with one identical condition into its arm pairs (OutputGuardSplit::obligations), at most
  // max_select_depth levels deep; the pair left at that depth is one more obligation. When that obligation is
  // not proved by the exact normal form or a complete linear reduction proof (LinearReductionPattern::prove),
  // its own same-condition levels are split the same way and each new arm pair is proved by those two proofs;
  // a pair left at the next depth is split again. Exact: select(c, A, B) = select(c, A', B') for every c when
  // A = A' and B = B' (the identity obligations already uses); it is tried only where the pair was otherwise
  // unproved, so no proof the routes found before is lost. Pairs already in `done` (proved earlier in the
  // family, e.g. the same arm of another part) are not proved again. Cost: O(chain length) node visits plus
  // one proof per new arm pair; no output point is enumerated. Typical use: a scatter through an index table
  // (a per-request state table), a chain of one arm per request, longer than max_select_depth.
  bool deeper_arm_obligations(Id reference, Id kernel, std::set<std::pair<Id, Id>> &done,
                              std::vector<std::pair<Id, Id>> &newly) {
    std::vector<std::pair<Id, Id>> todo{{reference, kernel}};
    while (!todo.empty()) {
      arena.check();
      const auto [left, right] = todo.back();
      todo.pop_back();
      const auto &x = arena.nodes[left], &y = arena.nodes[right];
      if (x.op != "select" || y.op != "select" || x.args.size() != 3 || y.args.size() != 3 || x.args[0] != y.args[0])
        return false;
      std::vector<std::pair<Id, Id>> arms;
      guard_split.obligations(left, right, arms);
      for (const auto &arm : arms) {
        if (done.contains(arm)) continue;
        if (prove_pair(checker, arm.first, arm.second)) { done.insert(arm); newly.push_back(arm); continue; }
        todo.push_back(arm);  // proved only if it is itself a same-condition select pair whose arms are
      }
    }
    ++arena.stats["select_arm_obligation_proofs"];
    return true;
  }
  // Cases on an output coordinate guard: every part must be equal on its own.
  void output_guard_split(FamilyState &f) {
    phase = "output_guard_split";
    double start = elapsed();
    try {
      if (auto parts = guard_split.split(f.reference_normal, f.kernel_normal)) {
        // Prove each part's obligations right after normalizing that part:
        // a later part's reference normalization replaces the active
        // reduction vocabulary these proofs consult.
        std::set<std::pair<Id, Id>> proved;
        J proofs = J::array();
        bool all = true;
        for (const auto &part : *parts) {
          std::vector<std::pair<Id, Id>> pairs;
          guard_split.obligations(checker.normalize(part.left, true), checker.normalize(part.right), pairs);
          for (const auto &pair : pairs) {
            const auto &[reference, kernel] = pair;
            if (proved.contains(pair)) continue;
            const auto proof = prove_pair(checker, reference, kernel);
            if (proof) { proofs.push_back(proof.then()); proved.insert(pair); continue; }
            if (std::vector<std::pair<Id, Id>> newly; deeper_arm_obligations(reference, kernel, proved, newly)) {
              proofs.push_back({{"method", "select_arm_obligations"}, {"arm_pairs", newly.size()}});
              proved.insert(pair); continue;
            }
            all = false;
            row["output_guard_split_decline"] = proof.reduction_decline;
            break;
          }
          if (!all) break;
        }
        if (all) {
          f.equal = true;
          row["output_guard_split_proof"] = {{"method", "cases_on_one_output_coordinate"},
              {"parts", parts->size()}, {"coverage", "the parts partition the coordinate's domain"},
              {"obligations", std::move(proofs)}};
        }
      } else if (!guard_split.last_failure.empty()) row["output_guard_split_decline"] = guard_split.last_failure;
    } catch (const Unsupported &) {
      row["output_guard_split_decline"] = "unsupported_restricted_normalization";
    }
    row["output_guard_split_s"] = elapsed() - start;
  }
  // The conditional-select route's candidates: the base elimination in its place among the base routes;
  // the equality-arms elimination only after every base route left the family unproved (after the
  // partial-function check), and only when its values differ from the base candidate's. So every family takes
  // the base computation first (a monotone route order).
  void conditional_select_candidate(FamilyState &f, ConditionalSelect *selects) {
    const bool base = selects == &conditional_selects;
    const std::string suffix = base ? "" : "_equality_arms";
    try {
      Id reference = selects->eliminate(f.reference_normal), kernel = selects->eliminate(f.kernel_normal);
      if (base) { f.conditional_base_reference = reference; f.conditional_base_kernel = kernel; }
      else if (reference == f.conditional_base_reference && kernel == f.conditional_base_kernel)
        return;  // the same values: already compared by the base candidate
      if (reference != f.reference_normal || kernel != f.kernel_normal) {
        reference = checker.normalize(reference, true);
        kernel = checker.normalize(kernel);
        J proof = {{"method", "selects_with_arms_equal_under_their_condition"}};
        if (!base) proof["rule_scope"] = "equality_arms";
        // The exact normal form, then the online softmax certificate (its decline recorded before the linear
        // reduction proof runs, so it stays in the row if that proof throws), then a linear reduction proof.
        f.equal = checker.scalar.equal(reference, kernel);
        if (!f.equal) {
          OnlineSoftmaxPattern online(checker);
          if (auto softmax = online.prove(reference, kernel)) {
            f.equal = true;
            proof["then"] = {{"method", "online_softmax"}, {"common_scale", arena.render(softmax->common_scale, 6)}};
          } else if (!online.last_failure.empty()) row["conditional_select_online_softmax_decline" + suffix] = online.last_failure;
        }
        if (!f.equal) {
          const auto pair = prove_pair(checker, reference, kernel, PairSteps::linear);
          if (pair) { f.equal = true; proof["then"] = pair.receipt; }
          else row["conditional_select_decline" + suffix] = pair.reduction_decline;
        }
        if (f.equal) row["conditional_select_proof"] = std::move(proof);
      } else if (!selects->last_failure.empty())
        row["conditional_select_decline" + suffix] = selects->last_failure;
    } catch (const Unsupported &) {
      row["conditional_select_decline" + suffix] = "unsupported_rewritten_normalization";
    }
  }
  // Selects whose arms agree wherever their condition holds are their unguarded arm.
  void conditional_select(FamilyState &f) {
    phase = "conditional_select";
    double start = elapsed();
    conditional_select_candidate(f, &conditional_selects);
    row["conditional_select_s"] = elapsed() - start;
  }
  // Cases on one output coordinate with a small domain. A family whose only free output
  // coordinate takes at most max_output_points values is equal when its instance at every
  // value is: both sides are imported again with the coordinate fixed (their coordinate
  // arithmetic and selections fold as for a single output), normalized, and compared by the
  // exact normal form or a complete linear reduction proof. Every instance is proved right
  // after its reference normalization, which sets the reduction vocabulary those proofs
  // consult. The first instance that is not proved ends the attempt; the last value is tried
  // first (a boundary of the domain). At most max_output_points instances per family. After
  // max_point_case_declines families declined here the route is not tried again in this
  // comparison: a bound on its work (instances cost time and nodes), not a statement about
  // the verdict. A family that declines here can still be proved by the partial-function
  // route below.
  void output_point_cases(FamilyState &f) {
    const size_t max_output_points = sentryward::work_bounds::RouteBound<size_t>(64);
    // Round 1: the option's value. Later rounds: no stop. The stop only spreads one route's work
    // over the families, and a later round compares every queued family again anyway. Lifting it is
    // a larger value of a route bound: exact. The extent bound above still scales per round.
    const size_t max_point_case_declines = round == 1 ? options.max_point_case_declines
                                                      : sentryward::work_bounds::LiftedValue<size_t>();
    phase = "output_point_cases";
    double start = elapsed();
    std::optional<size_t> axis; Z extent = 0;
    for (size_t i = 0; i < f.reference_family["shape"].size(); ++i) {
      const Q n = jq(f.reference_family["shape"][i]);
      if (n == 1) continue;
      if (axis || n.denominator() != 1 || n < 2 || n > Q(max_output_points)) {
        if (!axis && n.denominator() == 1 && n > Q(max_output_points)) point_case_hit();  // the extent bound
        axis.reset(); extent = 0; break;
      }
      axis = i; extent = n.numerator();
    }
    if (axis && extent >= 2 && point_case_declines < max_point_case_declines) {
      try {
        size_t proved = 0; bool all = true;
        J methods = J::object();
        for (Z step = 0; step < extent && all; ++step) {
          if (elapsed() > options.seconds) throw Timeout();
          const Z value = step == 0 ? Z(extent - 1) : Z(step - 1);
          const Importer::OutputPoint point{std::pair(*axis, value)};
          const Id reference = checker.normalize(reference_side.family(f.reference_family, "", point), true);
          const Id kernel = checker.normalize(kernel_side.family(f.kernel_family, reference_side.family_type(f.reference_family), point));
          ++arena.stats["output_point_instances"];
          const auto proof = prove_pair(checker, reference, kernel);
          if (proof.method == PairProof::exact) { ++proved; tally(methods, "exact_normal_form"); continue; }
          if (proof) {
            ++proved;
            tally(methods, proof.receipt.value("method", "linear_reduction"));
            continue;
          }
          all = false;
          f.point_reference = reference; f.point_kernel = kernel;
          row["output_point_cases_decline"] = {{"value", value.str()}, {"reason", proof.reduction_decline}, {"proved_before", proved}};
        }
        if (all) {
          f.equal = true;
          ++arena.stats["output_point_case_proofs"];
          row["output_point_cases_proof"] = {{"method", "cases_on_one_output_coordinate_by_value"},
              {"axis", *axis}, {"values", extent.str()},
              {"coverage", "every value of the coordinate's domain, each instance imported with the coordinate fixed"},
              {"instances", std::move(methods)}};
        }
      } catch (const Unsupported &) {
        row["output_point_cases_decline"] = "unsupported_point_instance";
      }
      // Later stages and families consult the family's own reference vocabulary again. Restoring
      // it is part of this optional route: a refusal there (the matcher's work budget, for
      // example) must not turn the comparison into a translation blocker, so it is only counted;
      // the next family normalizes its own reference in any case.
      if (!f.equal) {
        // A point-only family takes no later route.
        if (f.all_routes) {
          try { checker.normalize(f.reference_value, true); }
          catch (const Unsupported &) { ++arena.stats["output_point_case_restore_declines"]; }
        }
        ++point_case_declines; ++arena.stats["output_point_case_declines"];
      }
    }
    else if (axis && extent >= 2) {
      // Eligible, but the route had stopped: recorded so that a family it never tried is not
      // read as one it tried and could not prove.
      row["output_point_cases_not_attempted"] = {{"reason", "route_stopped_after_declined_families"},
          {"declined_families", point_case_declines}};
      ++arena.stats["output_point_case_not_attempted"];
      point_case_hit();  // the route's stop after declined families
    }
    row["output_point_cases_s"] = elapsed() - start;
  }
  // Rule (cases on every point of a select chain's coordinate, output_chain_split.hpp): only for
  // families every route above left unproved. Each part is proved right after its reference
  // normalization, as in the guard split; the first part that is not proved ends the attempt.
  void output_chain_split(FamilyState &f) {
    phase = "output_chain_split";
    const double start = elapsed();
    try {
      if (const Id v = chain_split.split_axis(f.reference_normal, f.kernel_normal); v != invalid) {
        const auto &domain = *arena.nodes[v].bounds;
        // The family dimension of v ("output:<i>", domain [0, shape[i] - 1]) for a re-import at a point.
        std::optional<size_t> dimension;
        if (const auto &tag = arena.nodes[v].tag; tag.size() > 7 && domain.first == 0 &&
            tag.find_first_not_of("0123456789", 7) == std::string::npos) {
          const size_t i = std::stoul(tag.substr(7));
          if (i < f.reference_family["shape"].size() && jq(f.reference_family["shape"][i]) == domain.second + 1) dimension = i;
        }
        std::set<std::pair<Id, Id>> proved;
        J methods = J::object();
        bool all = true; size_t parts = 0;
        for (Z k = domain.first.numerator(); k <= domain.second.numerator() && all; ++k) {
          if (elapsed() > options.seconds) throw Timeout();
          const auto part = chain_split.part(f.reference_normal, f.kernel_normal, v, k);
          ++parts;
          std::string reason;
          // A part's pair is proved by its exact normal form or a complete linear reduction; else by
          // its points: every point of the part's remaining output coordinates (at most
          // OutputChainSplit::max_nested_points), each restricted pair normalized and proved the
          // same way (points of a product of integer domains partition it).
          auto prove_pairs = [&](Id left_part, Id right_part, bool nested, auto &&self) -> bool {
            std::vector<std::pair<Id, Id>> pairs;
            guard_split.obligations(checker.normalize(left_part, true), checker.normalize(right_part), pairs);
            for (const auto &pair : pairs) {
              const auto &[reference, kernel] = pair;
              if (proved.contains(pair)) continue;
              const auto proof = prove_pair(checker, reference, kernel);
              if (proof) {
                tally(methods, proof.method == PairProof::exact ? std::string("exact_normal_form")
                                                                : proof.receipt.value("method", "linear_reduction"));
                proved.insert(pair);
                proved_equalities.record(reference, kernel); continue;
              }
              reason = proof.reduction_decline;
              if (std::vector<std::pair<Id, Id>> newly; deeper_arm_obligations(reference, kernel, proved, newly)) {
                tally(methods, "select_arm_obligations");
                for (const auto &arm : newly) proved_equalities.record(arm.first, arm.second);
                proved.insert(pair); proved_equalities.record(reference, kernel); continue;
              }
              // Exact proof reuse, as for whole families: earlier proved (part) equalities
              // substituted on both sides, then the same two proofs.
              if (!proved_equalities.empty()) {
                const auto reduced = proved_equalities.rewrite(kernel), wanted = proved_equalities.rewrite(reference);
                if (reduced && wanted && (*reduced != kernel || *wanted != reference)) {
                  const Id composed = checker.normalize(*reduced), target = checker.normalize(*wanted, true);
                  const bool reused = checker.scalar.equal(composed, target) ||
                                      bool(prove_pair(checker, target, composed, PairSteps::linear));
                  if (reused) {
                    tally(methods, "exact_proof_reuse"); proved.insert(pair);
                    proved_equalities.record(reference, kernel); continue;
                  }
                }
              }
              if (nested) return false;
              const auto points = chain_split.points(reference, kernel);
              if (!points) return false;
              for (const auto &[left, right] : *points)
                if (!self(left, right, true, self)) return false;
              ++arena.stats["output_chain_split_nested_points"];
              tally(methods, "nested_point_parts", points->size());
              proved.insert(pair);
            }
            return true;
          };
          bool part_proved = prove_pairs(part.left, part.right, false, prove_pairs);
          if (!part_proved && dimension) {
            // The part imported again with the coordinate fixed (as the output point cases do): its
            // coordinate arithmetic, fixed-table reads and selections then fold at import, which a
            // restriction of the normalized value does not redo. Same obligations and proofs.
            const Importer::OutputPoint point{std::pair(*dimension, k)};
            const Id left_point = reference_side.family(f.reference_family, "", point), right_point = kernel_side.family(f.kernel_family, reference_side.family_type(f.reference_family), point);
            part_proved = prove_pairs(left_point, right_point, false, prove_pairs);
            // Once more after a failed attempt: that attempt (its point cases included) normalized
            // the instances and registered their reduction definitions and closures, which the second
            // attempt's normalization and proofs consult. The same exact proofs; no new premise.
            if (!part_proved) {
              part_proved = prove_pairs(left_point, right_point, false, prove_pairs);
              if (part_proved) tally(methods, "imported_point_retries");
            }
            if (part_proved) tally(methods, "imported_points");
          }
          if (!part_proved) {
            all = false;
            row["output_chain_split_decline"] = {{"value", k.str()}, {"reason", reason}, {"parts_proved", parts - 1}};
          }
        }
        if (all) {
          f.equal = true;
          ++arena.stats["output_chain_split_proofs"];
          row["output_chain_split_proof"] = {{"method", "cases_on_every_point_of_one_output_coordinate"},
              {"axis", arena.nodes[v].tag}, {"parts", parts},
              {"coverage", "every point of the coordinate's integer domain"}, {"obligations", std::move(methods)}};
        } else {
          // As after the point cases: the next routes consult this family's own vocabulary.
          try { checker.normalize(f.reference_value, true); }
          catch (const Unsupported &) { ++arena.stats["output_chain_split_restore_declines"]; }
        }
      }
    } catch (const Unsupported &) {
      row["output_chain_split_decline"] = "unsupported_restricted_normalization";
    }
    row["output_chain_split_s"] = elapsed() - start;
  }
  // Rule (maximum tree = Max reduction, max_reduction_tree.hpp): kernel max trees that
  // cover a reference Max reduction Call are replaced by that Call. The last route before the partial-function
  // check, so a family that another route proves does not pay for it. The rewrite is an exact equality; the
  // family is proved only by the complete comparison of the rewritten value with the reference. Otherwise
  // the value stays as it was for the routes below (the rewritten one is reported with the failure).
  // Two candidates: the rewrite with the base rule scope first, then the one with the wider extended scope (more
  // targets, oriented equalities, split selection chains, scaled divisors of inactive clamps), when the first is
  // not proved and differs. The wider scope can drop a kernel clamp that the reference applies too (an FP8
  // quantizer's saturation of x / (max(amax, eps) / 448)), and its candidate is then unequal where the base
  // candidate is equal, so it never replaces the base one. A family the base scope proves takes exactly the base
  // computation (the extended scope is not run for it). Each rewrite is an exact equality; cost: at most both
  // rewrites and comparisons, the second only after the first declines.
  void max_reduction_tree(FamilyState &f) {
    phase = "max_reduction_tree";
    const auto start = elapsed();
    Id base_candidate = invalid;
    for (MaxReductionTree *trees : {&max_trees_base, &max_trees}) {
      const bool base = trees == &max_trees_base;
      const char *decline_key = base ? "max_reduction_tree_decline" : "max_reduction_tree_extended_decline";
      try {
        if (auto reduced = trees->rewrite(f.reference_normal, f.kernel_normal); reduced && *reduced != f.kernel_normal) {
          if (base) base_candidate = *reduced;
          else if (*reduced == base_candidate) break;  // the same value: already compared
          const Id composed = checker.normalize(*reduced);
          if (checker.scalar.equal(f.reference_normal, composed)) {
            f.equal = true;
            f.kernel_normal = composed;
            row["max_reduction_tree_proof"] = trees->last_receipt;
            if (!base) row["max_reduction_tree_proof"]["rule_scope"] = "extended";
            break;
          }
          if (!base && max_tree_then_reductions(checker, f.reference_normal, composed, *trees, row, f.equal, f.kernel_normal)) break;
          f.max_tree_kernel_normal = composed;
          row[decline_key] = {{"reason", "rewritten_value_not_equal"}, {"receipt", trees->last_receipt}};
        } else if (!trees->last_failure.empty() && trees->last_failure != "no_max_reduction_call") {
          row[decline_key] = trees->last_failure;
        }
      } catch (const Unsupported &e) {
        row[decline_key] = std::string("unsupported: ") + e.what();
      }
    }
    if (!f.equal && nan_case.empty() && max_trees.last_failure != "no_max_reduction_call" &&
        max_trees.last_failure != "no_max_tree")
      max_tree_cases(f);
    row["max_reduction_tree_s"] = elapsed() - start;
  }
  // Rule (max trees by cases on a split coordinate, e.g. a split-KV log-sum-exp). A reference that loops
  // over splits and stacks the per-split results is a select chain over the split coordinate v, one Max
  // Call per split (each over its own constant key range), while the kernel's family is one template in v:
  // its tree's leaves name keys c + n v, so no single Call covers them and the rule above declines. Here
  // both values are restricted to every value k of v (OutputChainSplit::part: restrict_axis, a point of
  // v's declared integer domain; the reference chain folds to its arm k), normalized, and each part is
  // proved by the rule above (the base scope, then the extended one with its reductions after the
  // rewrite, max_tree_then_reductions, also when the two rewrites agree), in its own instances that also
  // replace trees inside Fold bodies that do not depend on the binder (MaxReductionTree::fold_bodies: a
  // per-lane row-sum loop may subtract the row maximum inside the loop body; without it the sum keeps the
  // tree there and the reductions after the rewrite see two pivots). At v = k the tree is replaced by Call_k only if its leaves
  // cover every instance of Call_k; leaves of another split stay as further max operands, so a tree that
  // mixes two splits' key ranges is not that split's reduction and its part is not proved. The values of
  // v partition its domain, so equal parts make equal families. Exact; no premise. Not applied in a
  // comparison with an input NaN case split (inputs that may decode to NaN): there a kernel max.f32
  // drops a NaN that the reference's amax returns. Only for families the rule above left unproved after
  // it found a Max Call target and a kernel max tree; the first part that is not proved ends the attempt
  // and restores the family's reduction vocabulary. Cost: at most |v| restrictions and normalizations of
  // both values (O(nodes that depend on v) each) plus the rule's linear work per part (tree leaves +
  // instances, cached per (Call, tree)).
  void max_tree_cases(FamilyState &f) {
    const double cases_start = elapsed();
    try {
      if (const Id v = chain_split.split_axis(f.reference_normal, f.kernel_normal, 1); v != invalid) {
        ++arena.stats["max_reduction_tree_case_attempts"];
        const auto &domain = *arena.nodes[v].bounds;
        J parts = J::array();
        J decline;
        bool all = true;
        // One part's pair: the exact normal form, else the max-tree rule's two scopes.
        const auto prove_part = [&](Id reference, Id kernel, J &receipt) -> bool {
          if (checker.scalar.equal(reference, kernel)) { receipt = {{"method", "exact_normal_form"}}; return true; }
          J declines = J::object();
          for (MaxReductionTree *trees : {&case_trees_base, &case_trees}) {
            const bool base = trees == &case_trees_base;
            const char *scope = base ? "base" : "extended";
            const auto reduced = trees->rewrite(reference, kernel);
            if (!reduced || *reduced == kernel) { declines[scope] = trees->last_failure; continue; }
            const Id composed = checker.normalize(*reduced);
            if (checker.scalar.equal(reference, composed)) {
              receipt = trees->last_receipt;
              receipt["rule_scope"] = scope;
              return true;
            }
            if (!base) {
              J part_row = J::object();
              bool proved = false;
              Id out = composed;
              if (max_tree_then_reductions(checker, reference, composed, *trees, part_row, proved, out)) {
                receipt = std::move(part_row["max_reduction_tree_proof"]);
                return true;
              }
              declines[scope] = {{"reason", "rewritten_value_not_equal"},
                                 {"then", part_row.value("max_reduction_tree_then_declines", J())}};
            } else declines[scope] = "rewritten_value_not_equal";
          }
          receipt = std::move(declines);
          return false;
        };
        // One part (reference, kernel) at v = k: its guard obligations, each proved by prove_part.
        const auto prove_pairs = [&](Id left_part, Id right_part, J &receipts, J &failure) -> bool {
          std::vector<std::pair<Id, Id>> pairs;
          guard_split.obligations(checker.normalize(left_part, true), checker.normalize(right_part), pairs);
          for (const auto &[reference, kernel] : pairs) {
            J receipt;
            if (!prove_part(reference, kernel, receipt)) { failure = std::move(receipt); return false; }
            receipts.push_back(std::move(receipt));
          }
          return true;
        };
        for (Z k = domain.first.numerator(); k <= domain.second.numerator() && all; ++k) {
          if (elapsed() > options.seconds) throw Timeout();
          const auto part = chain_split.part(f.reference_normal, f.kernel_normal, v, k);
          J receipts = J::array(), failure;
          const bool proved = prove_pairs(part.left, part.right, receipts, failure);
          if (!proved) {
            all = false;
            decline = {{"value", k.str()}, {"parts_proved", parts.size()}, {"declines", std::move(failure)}};
          } else parts.push_back({{"value", k.str()}, {"obligations", std::move(receipts)}});
        }
        if (all) {
          f.equal = true;
          ++arena.stats["max_reduction_tree_case_proofs"];
          row["max_reduction_tree_proof"] = {{"method", "max_tree_cases_on_one_output_coordinate"},
              {"axis", arena.nodes[v].tag}, {"coverage", "every point of the coordinate's integer domain"},
              {"semantics", "real maximum: +0 = -0; every leaf and instance proved finite (no NaN) or -inf where "
                            "its mask holds; no input NaN case split"},
              {"parts", std::move(parts)}};
        } else {
          row["max_reduction_tree_cases_decline"] = std::move(decline);
          // As after the chain split: the next routes consult this family's own vocabulary.
          try { checker.normalize(f.reference_value, true); }
          catch (const Unsupported &) { ++arena.stats["max_reduction_tree_case_restore_declines"]; }
        }
      }
    } catch (const Unsupported &e) {
      row["max_reduction_tree_cases_decline"] = std::string("unsupported: ") + e.what();
      try { checker.normalize(f.reference_value, true); }
      catch (const Unsupported &) { ++arena.stats["max_reduction_tree_case_restore_declines"]; }
    }
    row["max_reduction_tree_cases_s"] = elapsed() - cases_start;
  }
  // Equal nonzero domains, then equal values on them (ExponentialPolynomial::equal_partial).
  void partial_function(FamilyState &f) {
    // Retain pre-normalization domains: cancellation must not erase holes.
    ExponentialPolynomial partial(arena, checker.ep_budget());
    auto raw_left = partial.domain(f.reference_value), raw_right = partial.domain(f.kernel_value);
    auto norm_left = partial.domain(f.reference_normal), norm_right = partial.domain(f.kernel_normal);
    if (raw_left.supported && raw_right.supported && norm_left.supported && norm_right.supported) {
      auto canonical_conditions = [&](const std::set<Id> &conditions) {
        std::set<Id> result;
        for (Id condition : conditions) result.insert(checker.normalize(condition));
        return result;
      };
      auto dl = canonical_conditions(raw_left.nonzero);
      auto dr = canonical_conditions(raw_right.nonzero);
      // Require both normalization steps to preserve the same domain.
      if (dl == dr && dl == norm_left.nonzero && dr == norm_right.nonzero &&
          partial.equal_partial(f.reference_normal, f.kernel_normal)) {
        f.equal = f.partial_equal = true;
        row["partial_function_proof"] = {{"method", "equal_nonzero_domains_then_ep_values"},
            {"nonzero_conditions", dl}, {"extra_input_assumptions", false}};
      }
    }
  }
  // The conditional-select route's equality-arms candidate (see conditional_select_candidate): after every base route.
  void conditional_select_equality_arms(FamilyState &f) {
    phase = "conditional_select_equality_arms";
    double start = elapsed();
    conditional_select_candidate(f, &conditional_selects_equality);
    row["conditional_select_equality_arms_s"] = elapsed() - start;
  }
  // Rule (concatenated-source split, concatenated_source_split.hpp): only for families
  // every route above left unproved (every base route, then the equality-arms candidate). The
  // reference value with every Sum / Max Fold split at the constant boundaries of its index (a torch.cat
  // over the reduced dimension) against the kernel value, by the exact normal form, the online softmax and
  // the linear reduction proofs (also after the unary composition), on one candidate: the split pair normalized, with the conditional-select route's equality-arms elimination applied
  // (it includes the base elimination), and both values normalized once more (the reference then has no Fold
  // left, so the kernel's sums are not closed into its Calls first; the linear reduction collects its targets from
  // the reference's Calls). Each step is an exact rewrite of the same pair. The family's reduction vocabulary is restored
  // afterwards. Like every route, it runs again in a later round for a family queued after a route-bound hit.
  void concatenated_source_split(FamilyState &f) {
    phase = "concatenated_source_split";
    const double start = elapsed();
    try {
      Checker::VocabularyScope scope(checker);
      const Id split = concatenated_sources.rewrite(f.reference_body);
      if (split == f.reference_body) row["concatenated_source_split_decline"] = concatenated_sources.last_failure;
      else {
        ++arena.stats["concatenated_source_split_attempts"];
        J declines = J::object();
        const auto prove = [&](Id reference, Id kernel, const char *candidate) -> std::optional<J> {
          auto proof = prove_pair(checker, reference, kernel, PairSteps::exact_softmax_linear);
          if (proof) return proof.then();
          J &decline = declines[candidate];
          decline = {{"online_softmax", proof.softmax_decline}, {"linear_reduction", proof.reduction_decline}};
          if (auto reduced = unary_reductions.rewrite(reference, kernel); reduced && *reduced != kernel) {
            const Id composed = concatenated_sources.normalize_kernel(*reduced);
            if (checker.scalar.equal(reference, composed)) return J{{"method", "unary_reduction_composition"}};
            auto again = prove_pair(checker, reference, composed, PairSteps::linear);
            if (again) {
              again.receipt["after_unary_composition"] = true;
              return std::move(again.receipt);
            }
            decline["after_unary_composition"] = again.reduction_decline;
          } else decline["unary_composition"] = unary_reductions.last_failure;
          return std::nullopt;
        };
        // One candidate: the split pair normalized, its Selects whose arms agree under their condition
        // eliminated (the conditional-select route's equality-arms instance, which also applies the base rule),
        // then both values normalized once more.
        const double normalize_start = elapsed();
        Id e = checker.normalize(split, true), o = concatenated_sources.normalize_kernel(f.kernel_body);
        const Id eliminated_e = conditional_selects_equality.eliminate(e), eliminated_o = conditional_selects_equality.eliminate(o);
        const char *candidate = eliminated_e != e || eliminated_o != o ? "equality_arms" : "normalized_again";
        e = checker.normalize(eliminated_e, true); o = concatenated_sources.normalize_kernel(eliminated_o);
        row["concatenated_source_split_normalize_s"] = elapsed() - normalize_start;
        if (auto proof = prove(e, o, candidate)) {
          f.equal = true;
          ++arena.stats["concatenated_source_split_proofs"];
          row["concatenated_source_split_proof"] = {{"method", "sum_and_max_folds_split_at_constant_index_boundaries"},
              {"candidate", candidate}, {"then", std::move(*proof)}};
        }
        if (!f.equal) row["concatenated_source_split_decline"] = std::move(declines);
      }
    } catch (const Unsupported &) {
      row["concatenated_source_split_decline"] = "unsupported_split_normalization";
    }
    row["concatenated_source_split_s"] = elapsed() - start;
  }
  // Rule (equal reciprocal-square-root guards, positive_guard_partial.hpp): after every route
  // above, for a family whose values are partial only through rsqrt of a finite argument. Same guard expressions
  // on both sides (same domain), then equal values on that domain: a partial-function proof.
  void positive_guard_partial(FamilyState &f) {
    phase = "positive_guard_partial";
    const double start = elapsed();
    PositiveGuardPartial guarded(checker);
    if (auto proof = guarded.prove(f.reference_value, f.kernel_value, f.reference_normal, f.kernel_normal)) {
      f.equal = f.partial_equal = true;
      row["partial_function_proof"] = std::move(*proof);
    } else if (guarded.last_failure != "no_positive_guard") row["positive_guard_partial_decline"] = guarded.last_failure;
    if (guarded.last_failure != "no_positive_guard") row["positive_guard_partial_s"] = elapsed() - start;
  }
  // Case 2 of the E8M0 NaN case split (rg::compare): equal NaN decode counts.
  void nan_case_split(FamilyState &f) {
    phase = "nan_case";
    const double start = elapsed();
    try {
      // The two sides decode the same bytes (as sets of (byte, address) per output), so a
      // NaN decode on one side is matched by one on the other.
      reference_side.nan_object = kernel_side.nan_object = "";
      const Id nl = reference_side.nan_family(f.reference_family), nr = kernel_side.nan_family(f.kernel_family);
      bool same = nl == nr;
      std::string reason;
      if (!same) std::tie(same, reason) = NanSitesEqual(checker, nl, nr, row);
      row["nan_case"] = !same ? "decode_sites_not_proven_equal"
          : nl != arena.zero ? "equal_nan_decode_sites"
          : std::all_of(nan_case.begin(), nan_case.end(), [](const auto &x) { return x.second == "e8m0"; })
          ? "no_e8m0_decodes" : "no_nan_code_decodes";
      if (!same) {
        f.equal = f.partial_equal = false;
        row["nan_case_failure"] = {{"reason", reason}, {"reference", arena.render(nl, 8)}, {"optimized", arena.render(nr, 8)}};
      }
    } catch (const Unsupported &e) {
      row["nan_case"] = "declined";
      row["nan_case_decline"] = {{"code", e.code}, {"message", e.what()}, {"details", e.details}};
      f.equal = f.partial_equal = false;
    }
    row["nan_case_s"] = elapsed() - start;
  }
};
} // namespace
ComparisonResult rg::compare(Document reference, Document kernel, J mapping, const ComparisonOptions& options,
    EquivalenceContext context, InputContract contract, const ContextBuilder& build_context) {
  auto begin = std::chrono::steady_clock::now();
  const Elapsed elapsed{begin};
  // Comparison segments (ComparisonOptions::segment_bytes). Every Arena-scoped object of
  // the comparison (the Arena, the importers' memos, normal forms, matcher caches and the
  // cross-family proof stores) lives for one segment; a segment ends at a family boundary once
  // its state reaches segment_bytes (as estimated by segment_bytes() in comparison_memory.hpp), and the
  // next segment rebuilds that state from these copies of the inputs, as the first segment did (the
  // mapping is kept: setup changes it only by bind_context_inputs, which is idempotent). Peak memory is then bounded by one
  // segment's Arena and caches instead of growing with the number of output families; shared
  // subexpressions are imported again in each segment (time for space). A family's proof never
  // spans segments, and a later segment does not consult equalities proved in an earlier one,
  // so segmenting can only leave a family unproved that a single Arena would have proved by
  // reuse, never the reverse. Without segment_bytes no copy is made and nothing changes.
  //
  // Comparison rounds (route bounds, work_bounds.h). Round 1 compares every family with every route
  // bound at its fixed value. A family that ends unproved after a route bound was hit in its
  // segment (from the segment's start up to the family's end: everything its computation could have
  // consulted, caches included) is compared again in the next round, a new segment rebuilt from these
  // copies of the inputs, with every route bound times options.route_bound_factor more (RouteRound).
  // A family unproved with no hit before its end in its segment is final: the computation that
  // decided it is the one any larger bound gives. A proved family is final in any round. The next
  // round compares first the families that were queued only because of an earlier family's hit,
  // then those whose own computation hit a bound, so that the first group is decided in that round
  // unless a bound is hit again before them. A round ends early when a refusal (Unsupported) follows
  // a hit in its segment: the refusal may be a route bound's, so the remaining families go to the
  // next round. Rounds end when no family is queued, at the time limit, or at the memory limit.
  // A family compared in a later round does not reuse equalities proved in families of earlier
  // rounds (as across memory segments).
  //
  // The output point-case route's two bound sites: its extent bound and its
  // stop after declined families. Both are checked before the route computes anything, so a hit at
  // either leaves no cut search and no cached entry behind. Hence (a) such a hit queues only the
  // family that hit it, never a later family of the segment; (b) a family whose only hits in its
  // segment (its own and every earlier family's) were these is queued for the point-case route
  // alone: every other route finished on it with no hit and no cut entry to read, so its negative
  // result is the one any larger bound gives. In its later rounds such a family is imported and
  // compared by the output point cases only (row "routes": "output_point_cases_only"), and is
  // final when that route ends unproved with no hit in its segment. A refusal after a hit queues
  // the rest of the round (above).
  const bool escalate = options.escalate_route_bounds;
  const EquivalenceContext context_input = options.segment_bytes || escalate ? context : EquivalenceContext{};
  const InputContract contract_input = options.segment_bytes || escalate ? contract : InputContract{};
  std::optional<std::chrono::steady_clock::time_point> deadline;
  size_t first_family = 0, segment_index = 0;
  bool more_segments = false;
  // Round state: the families of this round in order and the position of the next one; the families
  // queued for the next round (queued because of an earlier family's hit, or of their own).
  std::vector<size_t> active, next_clean, next_hit;
  bool active_ready = false;
  size_t position = 0, round = 1;
  std::uint64_t scale = 1;
  const std::uint64_t factor = std::max<std::uint64_t>(options.route_bound_factor, 2);
  // Hits of this round so far and its per-round record (route_bound_rounds).
  std::uint64_t round_hits_start = sentryward::work_bounds::Hits(), round_stack_start = sentryward::work_bounds::StackHits();
  double round_start = 0;
  auto round_sites = sentryward::work_bounds::SiteSnapshot();
  size_t round_families = 0, round_proved = 0, round_final = 0, round_queued = 0, stack_limited_families = 0;
  J round_records = J::array();
  // The record of the current round so far.
  const auto round_record = [&](const std::string &end) {
    J record = {{"round", round}, {"scale", scale}, {"families", round_families},
        {"proved", round_proved}, {"not_proven_final", round_final}, {"queued", round_queued},
        {"route_bound_hits", sentryward::work_bounds::Hits() - round_hits_start},
        {"stack_limit_hits", sentryward::work_bounds::StackHits() - round_stack_start},
        {"seconds", elapsed() - round_start}, {"end", end}};
    // The call sites this round hit most (work_bounds::RecordSite), at most 12.
    std::vector<std::pair<std::uint64_t, std::string>> sites;
    for (const auto &[site, count] : sentryward::work_bounds::SiteSnapshot()) {
      const auto before = round_sites.find(site);
      const std::uint64_t delta = count - (before == round_sites.end() ? 0 : before->second);
      if (delta) sites.emplace_back(delta, site);
    }
    std::sort(sites.begin(), sites.end(), std::greater<>());
    J top = J::object();
    for (size_t k = 0; k < sites.size() && k < 12; ++k) top[sites[k].second] = sites[k].first;
    record["hit_sites"] = std::move(top);
    return record;
  };
  // The round records so far for the caller (ComparisonOptions::on_rounds), the open round last.
  // O(rounds + sites) per call; at most every 2 s at family boundaries.
  double last_publish = 0;
  const auto publish_rounds = [&](const char *open) {
    if (!options.on_rounds) return;
    last_publish = elapsed();
    J per_round = round_records;
    if (open) per_round.push_back(round_record(open));
    options.on_rounds(J{{"factor", factor}, {"rounds", round}, {"per_round", std::move(per_round)}});
  };
  const auto close_round = [&](const std::string &end) {
    round_records.push_back(round_record(end));
    publish_rounds(nullptr);
  };
  // Starts the next round with the queued families (the documents are back in left and right).
  const auto next_round = [&] {
    active = std::move(next_clean);
    active.insert(active.end(), next_hit.begin(), next_hit.end());
    next_clean.clear(); next_hit.clear();
    position = first_family = 0;
    ++round; scale = sentryward::work_bounds::Scaled(scale, factor);
    round_hits_start = sentryward::work_bounds::Hits(); round_stack_start = sentryward::work_bounds::StackHits();
    round_start = elapsed();
    round_sites = sentryward::work_bounds::SiteSnapshot();
    round_families = active.size(); round_proved = round_final = round_queued = 0;
    more_segments = true;
  };
  ContextUsage usage;
  std::map<std::string, std::string> nan_case;  // objects (-> format) of the scale NaN case split (rebuilt per segment)
  // Sums of the segments' Arena-scoped statistics (one segment: its own values).
  std::map<std::string, uint64_t> stats, failures;
  J ep_profile;
  size_t arena_nodes = 0, pattern_nodes = 0, term_patterns = 0, piece_nodes = 0, reachable_nodes = 0;
  J segment_records = J::array();
  J r = {{"transport", "in_memory_objects"},
         {"status", "not_proven"},
         {"scope", "mapped_expression_equivalence"},
         {"engine", "reference_guided_cpp"},
         {"semantics", "ideal_real numerical contract; exact word/index "
                       "import; no added assumptions"},
         {"context_policy",
          "sidecar contexts not consumed; mapping premises retained"}};
  // Keep the active row across exceptions so interrupted work is reported.
  J row;
  bool row_open = false;
  FamilyReport family_report;
  const auto merge_row = [&] {
    if (!row_open) return;
    row_open = false;
    family_report.add(std::move(row));
  };
  std::string phase = "load";
  size_t passed = 0, finished = 0;
  size_t point_case_declines = 0;  // families whose output point cases declined (see below)
  // Hits at the output point-case route's two bound sites (see above), and the other hits: those
  // that may have cut a search or a cached entry.
  std::uint64_t point_hits = 0;
  const auto cutting_hits = [&] { return sentryward::work_bounds::Hits() - point_hits; };
  // Per family: 1 when its later rounds compare it by the output point cases only (see above).
  std::vector<std::uint8_t> point_only;
  // The family at which the comparison stopped (ComparisonOptions::stop_at_final_not_proven).
  std::optional<size_t> stopped_family;
  // The counterexample probe (counterexample_probe.hpp): its state lives across segments and rounds.
  cex::ProbeState probe_state;
  cex::ProbeOptions probe_options;
  probe_options.enabled = options.counterexample_probe;
  probe_options.scope = options.counterexample_scope;
  probe_options.scope_unchecked = options.counterexample_scope_unchecked;
  probe_options.time_floor = options.counterexample_time_floor;
  probe_options.conditions = options.branch_conditions;
  // Whether the floating range premise dropped a +-MAX operand in this segment's imports (Importer::in_range).
  const auto range_premise_used = [](const Arena &arena) {
    const auto it = arena.stats.find("range_premise_bounds_dropped");
    return it != arena.stats.end() && it->second != 0;
  };
  for (;; ++segment_index) {
  if (segment_index) {
    // Restart from the inputs: the previous segment's Arena-scoped state is gone.
    context = context_input;
    contract = contract_input;
    phase = "load";
    more_segments = false;
    sentryward::TrimHeap();
  }
  // This segment's round: every route bound at its scale (restored when the segment ends), and the
  // hits so far, against which a family's end is judged.
  sentryward::work_bounds::RouteRound route_round(scale);
  const std::uint64_t segment_hits = sentryward::work_bounds::Hits(), segment_stack_hits = sentryward::work_bounds::StackHits();
  const std::uint64_t segment_cutting = cutting_hits();
  std::uint64_t family_hits = segment_hits;  // Hits() when the current family started
  std::uint64_t family_point = point_hits;   // point_hits when the current family started
  std::optional<PreparedContext> prepared;
  Arena a(options.seconds);
  if (deadline) a.deadline = *deadline;  // one deadline for the whole comparison
  else deadline = a.deadline;
  // Rounds after the first end at the later-round share (ComparisonOptions::later_round_seconds).
  const bool share_round = round > 1 && options.later_round_seconds > 0;
  if (share_round)
    a.deadline = std::min(a.deadline, begin + std::chrono::milliseconds(int64_t(options.later_round_seconds * 1000)));
  Checker checker(a, true);
  checker.exponent_closure = [&checker](Id value, Id sid, const std::vector<Id> &parameters) {
    return LinearReductionPattern::owned_closure(checker, value, sid, parameters);
  };
  checker.scalar.profiling=options.ep_profile;
  // The comparison's route bounds at this round's scale. A case analysis splits on at most
  // case_variable_limit conditions (2^(N+1) cases): log2(factor) more conditions per round multiply
  // its cases by the factor; at most 62, the largest the case count's 64-bit shift allows.
  checker.case_variable_limit=std::min<size_t>(options.case_variable_limit +
      (round - 1) * static_cast<size_t>(std::bit_width(factor) - 1), 62);
  checker.case_rebuild_limit=sentryward::work_bounds::RouteBound(options.case_rebuild_limit);
  checker.chain_predicate_limit=sentryward::work_bounds::RouteBound(options.chain_predicate_limit);
  checker.chain_predicate_depth=sentryward::work_bounds::RouteBound(options.chain_predicate_depth);
  checker.budget_scale=options.budget_scale;
  checker.reduction_targets=options.reduction_targets;
  checker.scalar.budget=checker.ep_budget();
  // Reuse EP normal forms across scalar queries. They are exact functions of
  // immutable Arena nodes (partial-domain queries clear the shared memo before
  // and after); the memo is bounded by the EP cached-term budget.
  checker.scalar.reuse_cache=true;
  // This is a memoized DAG traversal, not a combinatorial search, bounded by the
  // Arena deadline and process memory limit; no visit cap truncates a valid large certificate.
  ExactProofReuse proved_equalities(checker);
  SegmentNodeVectors node_vectors;  // this segment's Arena node vectors, for its bound (comparison_memory.hpp)
  std::vector<Id> roots;
  try {
    if (reference.meta.value("numerical_semantics", "") != "ideal_real" ||
        kernel.meta.value("numerical_semantics", "") != "ideal_real")
      throw Unsupported("this checker requires explicit ideal_real semantics "
                        "on both cached expressions");
    if (!mapping.contains("outputs") ||
        !mapping["outputs"].contains("tensors") ||
        mapping["outputs"]["tensors"].empty())
      throw Unsupported("no mapped output families; an empty comparison is not "
                        "a completed proof");
    r["raw_nodes"] = {reference.nodes.size(), kernel.nodes.size()};
    if(kernel.meta.contains("source_semantics_recovery"))
      r["source_semantics_recovery"]=kernel.meta["source_semantics_recovery"];
    if(mapping.contains("checker_context") && mapping.at("checker_context").contains("input_contract")) {
      if(!contract.rules.empty())throw Unsupported("provide one input contract, not both mapping and API contracts");
      contract=InputContract::parse(mapping.at("checker_context").at("input_contract"));
    }
    contract.validate_mapping(mapping);
    if (!contract.rules.empty()) r["input_contract"]=contract.declaration;
    for(const auto &[key,rule]:contract.rules) {
      if(rule.range) context.assumptions.emplace_back(std::in_place_type<InputElementAssumption>,InputElementAssumption{
          rule.object,rule.element_type,Interval{rule.range->first,rule.range->second,true,true},rule.source,rule.region});
      else context.assumptions.emplace_back(std::in_place_type<InputElementAssumption>,InputElementAssumption{rule.object,rule.element_type,Finite{},rule.source,rule.region});
    }
    appendCallerPredicates(a,mapping,context);
    if (build_context) {
      phase = "native_context";
      build_context(a, mapping, context, r["native_context"]);
      r["context_policy"] = "explicit native caller premises; no implied provenance certification";
      r["semantics"] = "ideal_real numerical contract; exact word/index import; conditional on reported native premises, fixed input values and any input_contract";
    }
    bind_context_inputs(mapping,context);
    prepared.emplace(a,context);
    // E8M0 NaN case split (no finite premise; IEEE semantics: byte 255 decodes to NaN). Case 1,
    // no decoded byte an output reads is 255: the object imports under an internal finite rule,
    // exactly as under the premise, and each family is proved as usual. Case 2, some is 255: per
    // family, the counts of NaN decodes the two sides evaluate (Importer::nan_family) are proved
    // equal, so both outputs are NaN together. The rule is a case hypothesis, not a premise: it
    // is neither declared nor listed among the applied premises. An object with a declared rule
    // keeps it.
    nan_case.clear();
    // The same split covers E4M3 block scales (UE4M3 kernel reads, reference guard
    // (byte & 127) == 127): their NaN code is low seven bits 127, under the "e4m3" rule.
    {
      std::map<std::string, std::string> decoded;
      scale_decode_objects(reference, mapping.at("left_inputs"), decoded);
      scale_decode_objects(kernel, mapping.at("right_inputs"), decoded);
      for (const auto &[object, format] : decoded) {
        if (format.empty() || prepared->contract.find(object, format)) continue;
        bool both = true;
        for (const auto *side : {"left_inputs", "right_inputs"}) {
          bool found = false;
          for (const auto &name : mapping.at(side).value("allocations", J::object())) found |= name == object;
          both &= found;
        }
        if (!both) continue;
        prepared->contract.rules.emplace(std::pair(object, format),
            InputContract::Rule{object, format, "case hypothesis of the " + std::string(format == "e8m0" ? "E8M0" : "E4M3") +
                                " NaN case split (not a premise)", true, {}, {}, {}, {}});
        nan_case.emplace(object, format);
      }
    }
    if (segment_index) usage.give(*prepared);
    r["context_declaration"]=contextDeclaration(a,context);
    r["mapping_input_memory_constraints"]=mapping.value("input_memory_constraints",J::object());
    // The decided conditions of the input's user branch decisions as premises (branch_premises.hpp), before
    // either side is imported. Every segment rebuilds them in its own Arena.
    if (options.branch_conditions && options.counterexample_scope_unchecked == "user_branch_decisions") {
      phase = "branch_premises";
      r["branch_premises"] = addBranchPremises(a, *options.branch_conditions, mapping, *prepared, options);
    }
    phase = "scope_analysis";
    Importer reference_side(a, std::move(reference), mapping, "left", *prepared),
        kernel_side(a, std::move(kernel), mapping, "right", *prepared);
    reference_side.range_premise = kernel_side.range_premise = options.floating_range_premise;
    // Each side's typed-word predicates use the interpretation the other side reads an input with.
    reference_side.paired_integer_reads = Importer::integer_reads(kernel_side.document, mapping.at("right_inputs"));
    kernel_side.paired_integer_reads = Importer::integer_reads(reference_side.document, mapping.at("left_inputs"));
    reference_side.paired_integer_reads64 = Importer::integer_reads(kernel_side.document, mapping.at("right_inputs"), 64);
    kernel_side.paired_integer_reads64 = Importer::integer_reads(reference_side.document, mapping.at("left_inputs"), 64);
    {
      // Symbolic parameters both sides read (Importer::shared_parameters); a parameter field with a
      // constant on a side is not a symbol there (Importer::make reads the constant first).
      const auto reference_names = Importer::parameter_names(reference_side.document), kernel_names = Importer::parameter_names(kernel_side.document);
      for (const auto &name : reference_names)
        if (kernel_names.contains(name)) reference_side.shared_parameters.insert(name), kernel_side.shared_parameters.insert(name);
    }
    kernel_side.hardware_values = options.kernel_hardware_values;
    // The folded-constant reading (folded_constant.hpp): each side's floating literals in
    // arithmetic read as the other side's exact constants they are the correctly rounded value of. The scans
    // build nothing in the Arena; a constant is built only when a literal is read as it. O(raw nodes).
    FoldedConstantTable folded_reference, folded_kernel;
    if (reference_side.ideal && kernel_side.ideal) {
      folded_reference = FoldedConstantTable::scan(reference_side.document, mapping.at("left_inputs"), true);
      folded_kernel = FoldedConstantTable::scan(kernel_side.document, mapping.at("right_inputs"), false);
      reference_side.folded_constants = &folded_kernel; reference_side.folded_source = &kernel_side;
      kernel_side.folded_constants = &folded_reference; kernel_side.folded_source = &reference_side;
      reference_side.folded_exponent_ops = FoldedConstantTable::exponent_operations(reference_side.document);
      kernel_side.folded_exponent_ops = FoldedConstantTable::exponent_operations(kernel_side.document);
    }
    if (!nan_case.empty()) reference_side.nan_case_objects = kernel_side.nan_case_objects = &nan_case;
    FiniteStateReuse piece_equalities(checker, mapping);
    UnaryReductionComposition unary_reductions(checker);
    // The max-tree route's two rule scopes (max_reduction_tree.hpp): the base scope first, then the extended one.
    // One instance each, so each keeps the caches its scope computes.
    MaxReductionTree max_trees_base(checker, true), max_trees(checker);
    // The same two scopes for the route's cases on a split coordinate (below), which also replace trees inside Fold
    // bodies that do not depend on the binder (MaxReductionTree::fold_bodies). Own instances and caches, so the
    // family-level route above is unaffected by them.
    MaxReductionTree case_trees_base(checker, true), case_trees(checker);
    case_trees_base.fold_bodies = case_trees.fold_bodies = true;
    WelfordPatternPass::BoundaryCache welford_boundaries;
    AffineStateLimits affine_limits;
    affine_limits.states = sentryward::work_bounds::RouteBound(options.affine_state_max_states);
    AffineStatePattern affine_states(checker, affine_limits);
    AffineOutputDispatch affine_outputs(checker, affine_states);
    FiniteBilinearProjection bilinear(checker);
    OutputGuardSplit guard_split(checker);
    // The conditional-select route's two candidates: the base elimination first, then
    // the one that also removes Selects whose arms agree under an equality (equality_arms), when the first is
    // not proved and differs. One instance each, so each keeps its own memo.
    ConditionalSelect conditional_selects(checker), conditional_selects_equality(checker, true);
    ConcatenatedSourceSplit concatenated_sources(checker);
    InjectiveSelectChains injective_chains(a, contract.injective, mapping, &contract);
    OutputChainSplit chain_split(checker);
    // The probe draws an object injective within rows as an injective object: every draw then
    // satisfies the declared premise (a bijection is injective within every row); an object too large for its
    // range is not drawn at all (the probe declines it), never drawn with repeated indices in a row.
    std::set<std::pair<std::string, std::string>> probe_injective = contract.injective;
    for (const auto &[key, rows] : contract.injective_rows) probe_injective.insert(key);
    cex::CounterexampleProbe probe(a, reference_side, kernel_side, mapping, &*prepared, probe_options, probe_state, elapsed, options.seconds,
                                   &probe_injective);
    SegmentRoutes routes{options, elapsed, phase, row, r, round, point_case_declines, point_hits, a, checker, reference_side, kernel_side,
                         contract, nan_case, piece_equalities, unary_reductions, max_trees_base, max_trees,
                         case_trees_base, case_trees, welford_boundaries, affine_outputs, bilinear, guard_split,
                         conditional_selects, conditional_selects_equality, concatenated_sources, injective_chains,
                         chain_split, proved_equalities};
    if (!segment_index) r["timings"]["load_and_scope_analysis"] = elapsed();
    if (!reference_side.meta.value("outputs", J::array()).empty() ||
        !kernel_side.meta.value("outputs", J::array()).empty())
      throw Unsupported("point output mapping adapter is not implemented");
    std::map<std::string, const J *> reference_families, kernel_families;
    for (auto &f : reference_side.meta["output_families"])
      reference_families[f["allocation"]] = &f;
    for (auto &f : kernel_side.meta["output_families"])
      kernel_families[f["allocation"]] = &f;
    const auto &outputs = mapping["outputs"]["tensors"];
    r["total_output_families"] = outputs.size();
    size_t count = options.family_limit ? std::min(options.family_limit, outputs.size()) : outputs.size();
    std::string refusal;  // a refusal that ended this round early (route_bound_rounds)
    if (!active_ready) {
      active.resize(count);
      std::iota(active.begin(), active.end(), size_t(0));
      point_only.assign(count, 0);
      active_ready = true;
      round_families = count;
    }
    try {
    for (; position < active.size(); ++position) {
      const size_t j = active[position];
      if (position > first_family && options.segment_bytes && segment_bytes(a, checker) + node_vectors(a) >= options.segment_bytes) {
        // End this segment before family j; the documents move on to the next one.
        segment_records.push_back({{"round", round}, {"first_family", first_family}, {"families", position - first_family},
                                   {"arena_nodes", a.nodes.size()}, {"estimated_bytes", segment_bytes(a, checker) + node_vectors(a)},
                                   {"piece_union", piece_equalities.report()}});
        first_family = position;
        more_segments = true;
        reference = std::move(reference_side.document);
        kernel = std::move(kernel_side.document);
        break;
      }
      family_hits = sentryward::work_bounds::Hits();
      family_point = point_hits;
      if (elapsed() > options.seconds || (share_round && elapsed() > options.later_round_seconds))
        throw Timeout();
      if (options.on_rounds && elapsed() - last_publish >= 2) publish_rounds("open");
      const auto &out = outputs[j];
      const auto &reference_family = *reference_families.at(out["left_allocation"]),
                 &kernel_family = *kernel_families.at(out["right_allocation"]);
      for (auto pair : {std::pair("left", &reference_family), std::pair("right", &kernel_family)}) {
        auto &f = *pair.second;
        std::string side = pair.first;
        if (f["shape"] != out["shape"] ||
            f["strides_bytes"] != out[side + "_strides_bytes"] ||
            f["offset"] != out[side + "_offset"] ||
            f["element_bytes"] != out["element_bytes"])
          throw Unsupported("nonidentity output family mapping");
      }
      row = J{{"family", j}};
      row_open = true;
      // Every route, or (a family queued for them alone, see above) the output point cases only.
      FamilyState f{j, out, reference_family, kernel_family, !point_only[j]};
      if (!f.all_routes) row["routes"] = "output_point_cases_only";
      // Case analyses of this family that accepted a case by two identical non-finite values.
      const auto nonfinite_identities_before = a.stats["linear_reduction_case_nonfinite_identities"];
      // Proofs of this family by the zero-denominator case split (online_softmax_pattern.hpp); looked up
      // without inserting, so an absent counter stays absent from the counters report.
      const auto zero_denominator_proofs = [&a] {
        const auto it = a.stats.find("zero_denominator_case_split_proofs");
        return it == a.stats.end() ? uint64_t(0) : it->second;
      };
      const auto zero_denominator_proofs_before = zero_denominator_proofs();
      // Proofs of this family by the identical-infinity rule (ExponentialPolynomial::equal); looked up
      // without inserting, as above.
      const auto infinity_identities = [&a] {
        const auto it = a.stats.find("ep_infinity_identity_proofs");
        return it == a.stats.end() ? uint64_t(0) : it->second;
      };
      const auto infinity_identities_before = infinity_identities();
      if (f.all_routes) std::tie(f.reference_value, f.kernel_value) = routes.import_family(f);
      // The early counterexample probe: a sample of round 1's families, before their proof search.
      if (f.all_routes && round == 1 && probe.early_sample(j, outputs.size())) {
        const std::string saved_phase = std::exchange(phase, "counterexample_probe");
        probe.run(j, out, reference_family, kernel_family, f.reference_value, f.kernel_value, false, range_premise_used(a));
        phase = saved_phase;
      }
      routes.parametric_state(f);
      f.reference_body = f.reference_value; f.kernel_body = f.kernel_value;
      if (f.all_routes) routes.affine_state_pattern(f);
      {
        double start = elapsed();
        piece_equalities.seal_ready();
        row["piece_union_seal_s"] = elapsed() - start;
      }
      if (f.all_routes) {
        f.reference_body = routes.use_sealed_state(f, f.reference_body, true);
        f.kernel_body = routes.use_sealed_state(f, f.kernel_body, false);
      }
      // The point cases import and normalize their own instances: a point-only family keeps the
      // imported values (for its report) without normalizing them.
      f.reference_normal = routes.stage("left_normalize_s", [&] {
        return f.template_equal || !f.all_routes ? f.reference_body : checker.normalize(f.reference_body, true);
      });
      f.kernel_normal = routes.stage("right_normalize_s", [&] {
        return f.template_equal || !f.all_routes ? f.kernel_body : checker.normalize(f.kernel_body);
      });
      // The routes, in order; each runs only while the family is unproved.
      f.equal = f.template_equal || (f.all_routes && checker.scalar.equal(f.reference_normal, f.kernel_normal));
      if (!f.equal && f.all_routes) routes.shared_normaliser(f);
      if (!f.equal && f.all_routes && (!contract.injective.empty() || !contract.injective_rows.empty()))
        routes.injective_select_chains(f);
      if (!f.equal && f.state_abstracted) routes.abstracted_state_output(f);
      if (!f.equal && f.all_routes && !f.state_abstracted) routes.unary_reduction_composition(f);
      if (!f.equal && f.all_routes) routes.state_pattern(f);
      if (!f.equal && f.all_routes && !f.state_abstracted) routes.piece_union_reuse(f);
      for(const auto& [canonical,alternative]:checker.complete_reduction_equalities)
        proved_equalities.record(canonical,alternative);
      checker.complete_reduction_equalities.clear();
      if (!f.equal && f.all_routes && !proved_equalities.empty()) routes.proof_reuse(f);
      if (!f.equal && f.all_routes && !f.template_equal) routes.common_shell(f);
      if (!f.equal && f.all_routes && !f.template_equal) routes.congruent_operands(f);
      if (!f.equal && f.all_routes && !f.template_equal && a.split_stage_clamps) routes.saturating_split_sums(f);
      // The two values themselves a comparison and its select(c, 1, 0) (comparison_selection_pair),
      // e.g. a bool mask output stored from selp.u16 1, 0. Only for families every route above left unproved.
      if (!f.equal && f.all_routes && !f.template_equal &&
          (comparison_selection_pair(a, f.reference_normal, f.kernel_normal) || comparison_selection_pair(a, f.kernel_normal, f.reference_normal))) {
        f.equal = true;
        ++a.stats["comparison_selection_outputs"];
        row["comparison_selection_proof"] = "a comparison and select(comparison, 1, 0) are the same 0/1 value";
      }
      if (!f.equal && f.all_routes) routes.output_guard_split(f);
      if (!f.equal && f.all_routes) routes.conditional_select(f);
      if (!f.equal && !f.template_equal) routes.output_point_cases(f);
      if (!f.equal && f.all_routes && !f.template_equal) routes.output_chain_split(f);
      if (!f.equal && f.all_routes) routes.max_reduction_tree(f);
      if (!f.equal && f.all_routes) routes.partial_function(f);
      if (!f.equal && f.all_routes) routes.conditional_select_equality_arms(f);
      if (!f.equal && f.all_routes && !f.template_equal) routes.concatenated_source_split(f);
      // Rule (rank selection, rank_selection.hpp): after every route above.
      if (!f.equal && f.all_routes && !f.template_equal) {
        phase = "rank_selection";
        f.equal = RankSelection::route(checker, f.reference_value, f.kernel_normal, row);
      }
      if (!f.equal && f.all_routes && !f.template_equal && f.reference_value != invalid && f.kernel_value != invalid &&
          (!a.nodes[f.reference_value].facts.finite || !a.nodes[f.kernel_value].facts.finite))
        routes.positive_guard_partial(f);
      if (!f.all_routes) {
        if (f.equal || f.point_reference == invalid) {
          std::tie(f.reference_value, f.kernel_value) = routes.import_family(f);
          f.reference_normal = f.reference_value; f.kernel_normal = f.kernel_value;
        } else { f.reference_normal = f.point_reference; f.kernel_normal = f.point_kernel; }
      }
      if (f.equal && !nan_case.empty()) routes.nan_case_split(f);
      row["total_definedness"] = f.reference_value != invalid && f.kernel_value != invalid && a.nodes[f.reference_value].facts.finite && a.nodes[f.kernel_value].facts.finite
          ? "proved" : "not_proven";
      // A family whose proofs included a case analysis that accepted a case by two identical
      // values not proved finite (the same -inf, or the same undefinedness) is not labelled a total
      // value proof: its two sides are equal as partial functions in every case. Counted over the
      // family's whole comparison, so an analysis in a route that did not end the proof marks it too.
      // A family proved with the identical-infinity rule is labelled the same way (both sides are the
      // same infinity there, a value not proved finite).
      const bool nonfinite_identity = f.equal && !f.partial_equal &&
          (a.stats["linear_reduction_case_nonfinite_identities"] != nonfinite_identities_before ||
           infinity_identities() != infinity_identities_before);
      // A family proved by the zero-denominator case split: equal values
      // where the reference denominator is positive, the same non-finite IEEE class (NaN for 0/0, or the
      // same infinity) on both sides where it is zero, decided from the inputs on both sides. Its
      // undefined inputs are exactly the reference's, so it is not reported as total definedness not
      // proven; it is counted apart (definedness.zero_denominator_case_split_families).
      const bool zero_denominator_split = f.equal && !f.partial_equal && !nonfinite_identity &&
          zero_denominator_proofs() != zero_denominator_proofs_before;
      if (zero_denominator_split && row["total_definedness"] != "proved")
        row["total_definedness"] = "undefined_exactly_where_the_reference_is";
      row["equivalence_contract"] = f.partial_equal ? "same_domain_and_equal_values"
          : nonfinite_identity ? "same_value_in_every_case_with_identical_nonfinite_values"
          : zero_denominator_split ? "equal_values_where_the_denominator_is_positive_and_the_same_nonfinite_value_where_it_is_zero"
          : "existing_total_value_proof";
      if (f.equal && !f.partial_equal) {
        if (f.state_abstracted)
          row["piece_union_proof"] = "complete proved pieces; exact finite-domain coverage; shared defined state; complete outer equality";
        double start = elapsed();
        // Preserve the complete imported expressions and their original local
        // domains. A successful normalization equality is also a full proof.
        piece_equalities.record(f.reference_value, f.kernel_value, reference_family, kernel_family);
        row["piece_union_record_s"] = elapsed() - start;
        if (f.all_routes && !f.template_equal && f.reference_normal != f.kernel_normal) proved_equalities.record(f.reference_normal, f.kernel_normal);
      }
      row["cumulative_elapsed_s"]=elapsed();
      // Rounds (see above): unproved after a route bound was hit in this segment, the family is
      // compared again in the next round, unless the bounds are already at their largest scale.
      // A point-case hit queues only the family that hit it; any other hit in the segment queues
      // every later unproved family (it may have cut an entry they read). Queued with only
      // point-case hits in the segment (and no stack hit, after which a negative route result is
      // not final), the family's later rounds take the point cases alone.
      const bool own_point_hit = point_hits != family_point, cut = cutting_hits() != segment_cutting;
      // The targeted counterexample probe of a family this round leaves unproved (queued or final).
      if (!f.equal && f.reference_value != invalid && f.kernel_value != invalid && probe.targeted_wanted(j)) {
        const std::string saved_phase = std::exchange(phase, "counterexample_probe");
        probe.run(j, out, reference_family, kernel_family, f.reference_value, f.kernel_value, true, range_premise_used(a));
        phase = saved_phase;
      }
      if (!f.equal && escalate && (own_point_hit || cut) && scale < sentryward::work_bounds::kLifted) {
        if (!cut && sentryward::work_bounds::StackHits() == segment_stack_hits) point_only[j] = 1;
        (sentryward::work_bounds::Hits() != family_hits ? next_hit : next_clean).push_back(j);
        ++round_queued;
        row_open = false;
        row = J();
        continue;
      }
      // A depth guard at its stack cap was hit before this unproved family ended (work_bounds.h).
      if (!f.equal && sentryward::work_bounds::StackHits() != segment_stack_hits) {
        ++stack_limited_families;
        row["stack_limited"] = true;
      }
      row["status"] = f.equal ? "equivalent" : "not_proven";
      if (!f.equal)
        family_report.add_failure_expressions(row, a, f.reference_normal, f.max_tree_kernel_normal != invalid ? f.max_tree_kernel_normal : f.kernel_normal);
      ++finished;
      if (f.equal)
        ++passed;
      ++(f.equal ? round_proved : round_final);
      roots.push_back(f.reference_normal);
      roots.push_back(f.kernel_normal);
      merge_row();
      // A final not-proven family: the comparison cannot become equivalent at any bound.
      if (!f.equal && options.stop_at_final_not_proven) {
        stopped_family = j;
        ++position;
        break;
      }
    }
    } catch (const Unsupported &e) {
      // A refusal after a route bound was hit in this segment may be that bound's (the local
      // matcher's work bound, for one): the families of the round not yet decided go to the next
      // round. Without a hit before it the refusal is the comparison's result.
      if (!escalate || sentryward::work_bounds::Hits() == segment_hits || scale >= sentryward::work_bounds::kLifted) throw;
      if (row_open && position < active.size()) {
        (sentryward::work_bounds::Hits() != family_hits ? next_hit : next_clean).push_back(active[position]);
        ++round_queued; ++position;
      }
      row_open = false;
      row = J();
      for (; position < active.size(); ++position) { next_clean.push_back(active[position]); ++round_queued; }
      refusal = e.code.empty() ? std::string("unsupported") : e.code;
    }
    if (stopped_family) { next_clean.clear(); next_hit.clear(); }
    if (!more_segments && (!next_clean.empty() || !next_hit.empty())) {
      close_round(refusal.empty() ? "families_queued" : "refusal_after_route_bound_hit: " + refusal);
      next_round();
      point_case_declines = 0;
      reference = std::move(reference_side.document);
      kernel = std::move(kernel_side.document);
    }
    if (!more_segments) {
    r["piece_union"] = piece_equalities.report();
    if (passed == outputs.size())
      r["status"] = "equivalent";
    else if (passed == count && count)
      r["status"] = "partial_scope_equivalent";
    }
  } catch (const cex::CounterexampleFound &e) {
    // A certified counterexample: the two sides differ at a valid input; no proof can follow.
    r["status"] = "not_equivalent";
    // The reason: unconfirmed_counterexample when the probe did not confirm the witness (its branch scope is
    // unchecked); certified_safeguard_constant when the safeguard-constant certificate holds;
    // certified_counterexample when the floating evaluation also certifies different hardware outputs;
    // certified_ideal_real for any other certified ideal-real difference (its label stays in the record).
    r["reason"] = !e.report.value("confirmed", false) ? "unconfirmed_counterexample"
                  : e.report.contains("safeguard_certificate") ? "certified_safeguard_constant"
                  : e.report.value("differs_in_floating", "") == "yes" ? "certified_counterexample" : "certified_ideal_real";
    r["counterexample"] = e.report;
    next_clean.clear(); next_hit.clear();
    more_segments = false;
    row_open = false;
    row = J();
  } catch (const Unsupported &e) {
    r["status"] = "translation_or_supported_fragment_blocked";
    r["reason"] = e.code;
    r["diagnostics"] = J::array({{{"code",e.code},{"message",e.what()},
      {"stage",(e.code=="input_alignment_not_proven" || e.code.starts_with("saturation_")) ? "equivalence_import" : phase},{"details",e.details}}});
    r["blocked_stage"] = phase;
  } catch (const Timeout &e) {
    r["status"] = "timeout";
    r["reason"] = "time_budget_exceeded";
    r["message"] = e.what();
    r["blocked_stage"] = phase;
    if (share_round && elapsed() < options.seconds) r["stopped_at_later_round_share"] = true;
    // Before this segment's state is released (that can take a while for a large Arena).
    publish_rounds("timeout");
  } catch (const std::bad_alloc &e) {
    r["status"] = "allocation_failed";
    r["reason"] = "memory_allocation_failed";
  } catch (const std::exception &e) {
    r["status"] = "internal_error";
    r["reason"] = "unexpected_exception";
    r["message"] = e.what();
    r["blocked_stage"] = phase;
  }
  // This segment's Arena-scoped statistics, added to those of earlier segments.
  for (const auto &[key, value] : a.stats) stats[key] += value;
  for (const auto &[key, value] : checker.failures) failures[key] += value;
  add_numeric(ep_profile, checker.scalar.profile());
  arena_nodes += a.nodes.size();
  pattern_nodes += checker.patterns.nodes.size();
  term_patterns += checker.specs.size();
  piece_nodes += checker.pieces.size();
  {
    std::unordered_set<Id> reachable;
    while (!roots.empty()) {
      Id n = roots.back();
      roots.pop_back();
      if (!reachable.insert(n).second)
        continue;
      for (Id x : a.nodes[n].args)
        roots.push_back(x);
    }
    reachable_nodes += reachable.size();
  }
  if (more_segments) {
    usage.take(*prepared);
    continue;
  }
  if (segment_index) segment_records.push_back({{"round", round}, {"first_family", first_family}, {"families", position - first_family},
      {"arena_nodes", a.nodes.size()}, {"piece_union", r.value("piece_union", J())}});
  r["input_contract_applied_reads"] = J::array();
  {
    auto reads = prepared ? prepared->contract.applied : contract.applied;
    if (segment_index) reads.insert(usage.contract_reads.begin(), usage.contract_reads.end());
    for(const auto &[side,object,type]:reads)
      if(!nan_case.contains(object) || nan_case.at(object)!=type)
        r["input_contract_applied_reads"].push_back(J{{"side",side},{"object",object},{"element_type",type}});
  }
  r["equivalence_context"]={{"element_assumptions",std::count_if(context.assumptions.begin(),context.assumptions.end(),
        [](const Assumption &value){return std::holds_alternative<InputElementAssumption>(value);})},
      {"fixed_input_elements",context.fixed_inputs.size()},
      {"applied_predicates",prepared ? prepared->applied_predicates.size() : 0},
      {"scoped_predicates",prepared ? prepared->scoped_predicates.configured_count() : 0}};
  if (prepared && prepared->scoped_predicates.configured_count())
    r["scoped_predicate_context"] = prepared->scoped_predicates.report();
  if (prepared && r.contains("branch_premises") && r["branch_premises"].is_object())
    r["branch_premises"]["applied"] = {{"premises", prepared->applied_predicates.size()},
                                       {"opposites", prepared->applied_refutations.size()}};
  if (prepared && !context.fixed_inputs.empty())
    r["fixed_input_context"] = fixed_input_context_report(*prepared);
  break;
  }
  close_round(r.value("status", std::string("not_proven")));
  // A depth guard at its stack cap (work_bounds::DepthBound) was hit before a family that stayed
  // unproved: the recursion needed more call stack than the analysis thread has. A memory limit,
  // not a verdict.
  if (stack_limited_families && r.value("status", std::string()) != "equivalent" &&
      r.value("status", std::string()) != "not_equivalent" &&
      r.value("status", std::string()) != "timeout" && r.value("status", std::string()) != "allocation_failed") {
    r["status"] = "memory_limit_exceeded";
    r["reason"] = "call_stack_limit";
    r["message"] = std::to_string(stack_limited_families) + " output families stayed unproved after a recursion reached "
        "the depth the analysis thread's stack allows (" + std::to_string(sentryward::work_bounds::AnalysisStackBytes() >> 20) + " MiB)";
  }
  if (stopped_family) r["stopped_at_final_not_proven"] = {{"family", *stopped_family}, {"round", round}};
  {
    size_t point_only_families = 0;
    for (const auto mode : point_only) point_only_families += mode;
    if (point_only_families) r["point_case_only_families"] = point_only_families;
  }
  r["route_bound_rounds"] = {{"policy", "round 1 at the fixed route bounds; a family unproved after a route bound was hit "
                                        "in its segment is compared again with every route bound times the factor; "
                                        "a hit at the output point-case route's extent bound or stop queues only its "
                                        "family, for that route alone when no other bound was hit in its segment"},
                             {"factor", factor}, {"rounds", round}, {"per_round", std::move(round_records)}};
  if (!nan_case.empty()) {
    J e8m0 = J::array(), e4m3 = J::array();
    for (const auto &[object, format] : nan_case) (format == "e8m0" ? e8m0 : e4m3).push_back(object);
    const auto split = [&](const J &objects, const char *semantics, const char *code) {
      return J{{"objects", objects}, {"semantics", semantics},
               {"method", std::string("case 1 (no decoded byte ") + code + " read by an output): the family proof under "
                          "that hypothesis; case 2: both sides decode the same set of scale bytes per output, each "
                          "decode reaching the output only through NaN-propagating operations, so both outputs are NaN"},
               {"decode_sites", stats["nan_case_decode_sites"]}};
    };
    if (!e8m0.empty())
      r["e8m0_nan_case_split"] = split(e8m0, "IEEE: E8M0 byte 255 decodes to NaN; no finiteness premise", "255");
    if (!e4m3.empty())
      r["e4m3_nan_case_split"] = split(e4m3, "E4M3/UE4M3 bytes with low seven bits 127 decode to NaN; no finiteness premise",
                                       "with low seven bits 127");
  }
  r["idealizations_applied"] = J::array();
  if (stats["ideal_compiler_lse_sequences"])
    r["idealizations_applied"].push_back("complete binary32 PTX lg2 LSE tail is ln(mass)+ln(2)*base2_pivot; mass and pivot coefficients are retained");
  if (stats["ideal_compiler_log2_polynomials"])
    r["idealizations_applied"].push_back("complete typed RN-FMA binary32 log2 polynomial with subnormal and exceptional guards is ideal Log2 on proved finite positive input");
  // Looked up without inserting: an absent counter stays absent from the counters report.
  const auto counted = [&](const char *key) {
    const auto it = stats.find(key);
    return it != stats.end() && it->second;
  };
  if (counted("ideal_compiler_log1p_polynomials"))
    r["idealizations_applied"].push_back("complete typed RN-FMA binary32 log1pf polynomial with exponent-field reduction and exceptional guards is ideal Log(1+u) on proved finite nonnegative input");
  if (counted("ideal_rounded_constants"))
    r["idealizations_applied"].push_back("a binary32/binary64 literal equal to the rounded ln(2) or log2(e) of its operation's format is that exact constant in floating Add/Subtract/Multiply/Fma/Divide/Reciprocal");
  if (counted("ideal_split_constant_pairs"))
    r["idealizations_applied"].push_back("a high/low split constant Fma(x, RN(c - RN(c)), Fma(x, RN(c), z)) for c = ln(2) or log2(e) is x*c + z");
  r["access_validity"] = stats["symbolic_byte_reads_without_extent_proof"] ? "not_proven" : "no_unresolved_symbolic_byte_reads";
  merge_row();
  size_t defined_families = 0, partial_families = 0, nonfinite_identity_families = 0, zero_denominator_families = 0;
  for (const auto &group : family_report.groups()) {
    const auto members = group["count"].get<size_t>();
    if (group["record"].value("total_definedness", "not_proven") == "proved") defined_families += members;
    if (group["record"].value("total_definedness", "") == "undefined_exactly_where_the_reference_is")
      zero_denominator_families += members;
    if (group["record"].contains("partial_function_proof")) partial_families += members;
    if (group["record"].value("equivalence_contract", "") == "same_value_in_every_case_with_identical_nonfinite_values")
      nonfinite_identity_families += members;
  }
  const bool all_finished = finished && finished == r.value("total_output_families", size_t(0));
  r["definedness"] = {{"status", all_finished && defined_families == finished ? "proved"
      : all_finished && zero_denominator_families && defined_families + zero_denominator_families == finished
      ? "undefined_exactly_where_the_reference_is" : "not_proven"},
      {"proved_families", defined_families}, {"partial_equivalence_families", partial_families}};
  // Reported only when present, so that other reports keep their form.
  if (nonfinite_identity_families) r["definedness"]["nonfinite_identity_families"] = nonfinite_identity_families;
  if (zero_denominator_families) r["definedness"]["zero_denominator_case_split_families"] = zero_denominator_families;
  r["equivalence_contract"] = "same_domain_and_equal_values; total definedness reported separately";
  r["equivalent_families"] = passed;
  r["finished_families"] = finished;
  r["elapsed_s"] = elapsed();
  struct rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  r["peak_rss_kib"] = ru.ru_maxrss;
#ifdef __APPLE__
  r["peak_rss_kib"] = ru.ru_maxrss / 1024;
#endif
  r["peak_rss_scope"] = "process_lifetime_not_comparison_delta";
  // Sums over the comparison segments (one segment: that segment's own values).
  r["arena_nodes"] = arena_nodes;
  r["pattern_nodes"] = pattern_nodes;
  r["reference_term_patterns"] = term_patterns;
  r["piece_nodes"] = piece_nodes;
  r["scalar_engine"] = "mandatory_exponential_polynomial";
  r["ep_profile"] = std::move(ep_profile);
  r["counters"] = stats;
  r["unmatched_reasons"] = failures;
  r["prerequisites"] = "caller must combine numerical proof with synchronization, memory and scope results";
  for (const auto *stage : {"left_import_s", "left_normalize_s",
                            "right_import_s", "right_normalize_s", "state_pattern_s", "proof_reuse_s",
                            "piece_union_record_s", "piece_union_reuse_s", "piece_union_seal_s", "parametric_state_s", "affine_state_pattern_s", "exponential_polynomial_s"}) {
    double sum = 0;
    for (const auto &group : family_report.groups())
      sum += group["timing_s"].value(stage, 0.0);
    r["stages_s"][stage] = sum;
  }
  r["counterexample_probe"] = probe_state.report();
  r["failure_expression_samples"] = family_report.expression_samples();
  // Per-element uncompared regions of the binding (alignOutputs), reported only when declared.
  if (mapping.contains("uncompared_element_regions")) r["uncompared_element_regions"] = mapping.at("uncompared_element_regions");
  r["row_groups"] = family_report.take_groups();
  r["normalized_reachable_nodes"] = reachable_nodes;
  // Reported only for a segmented comparison, so that other reports keep their form.
  if (segment_index) r["comparison_segments"] = {{"segments", segment_index + 1},
      {"estimated_bytes_threshold", options.segment_bytes},
      {"method", "Arena-scoped state rebuilt from the inputs at a family boundary once a segment's estimated "
                 "state size reaches the threshold (a memory bound); proofs and proof reuse stay within a segment"},
      {"per_segment", std::move(segment_records)}};
  return ComparisonResult::from_report(std::move(r));
}
