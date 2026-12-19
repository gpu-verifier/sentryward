#pragma once
// The counterexample probe of the equivalence comparison.
//
// For one output family it evaluates the comparison's own Arena roots of both sides (the reference's
// and the kernel's family value, as imported: every reading of the comparison applied) at a few output
// elements under a few deterministic inputs. When the two values are certified different (both defined,
// disjoint enclosures) at an input that satisfies every input declaration, it builds a witness report
// and throws CounterexampleFound; the comparison then stops with status not_equivalent. A decline is
// never a verdict. The probe creates no Arena node and changes no comparison state.
#include "counterexample_eval.hpp"
#include "importer.hpp"

namespace rg::cex {

struct CounterexampleFound : std::exception {
  J report;
  explicit CounterexampleFound(J r) : report(std::move(r)) {}
  const char *what() const noexcept override { return "certified counterexample"; }
};

struct ProbeOptions {
  bool enabled = true;
  size_t early_families = 32, targeted_families = 64;
  size_t early_elements = 2, targeted_elements = 8;
  // Further output elements labelled per mode whose candidate's floating label stays unknown (run, "Further
  // elements").
  size_t further_elements = 16;
  uint64_t early_steps = 4000000, targeted_steps = 16000000;
  size_t memo_entries = 4000000;
  // Wall-clock guard: total probe time at most floor + share x the comparison's elapsed time.
  double time_floor = 5.0, time_share = 0.10;
  // Once a certified difference is found the comparison will stop, so the rest of its time is not needed: the
  // label and the search for a floating-certified witness in the same family get up to this many seconds.
  double refine_seconds = 60.0;
  J scope = J::object();  // branch decisions of the input (the analysis scope of the kernel expression)
  // Nonempty: the kernel expression holds only under branch decisions whose conditions the probe does not evaluate
  // (the reason, e.g. "user_branch_decisions"). A certified difference is then no witness: it is recorded as an
  // unconfirmed candidate and the comparison goes on.
  std::string scope_unchecked;
  // The floating label's own budget per side (steps; its time is the refinement window).
  uint64_t label_steps = 64000000;
  // The kernel's decided branch conditions. With scope_unchecked "user_branch_decisions"
  // a certified difference is a witness only when every condition is certainly on its decided side at the witness
  // input (check_conditions); otherwise it stays a scope-unchecked candidate. Null: none captured.
  std::shared_ptr<const ConditionSet> conditions;
  // The condition check's own budget: steps per evaluation mode, and at most this many seconds (capped by the
  // comparison's time limit).
  uint64_t condition_steps = 256000000;
  double condition_seconds = 60.0;
};

// Probe state kept across the comparison's segments and rounds.
struct ProbeState {
  std::set<size_t> early_done, targeted_done;
  uint64_t families_probed = 0, elements = 0, evaluations = 0, compared = 0, steps = 0;
  uint64_t raw_evaluations = 0;
  size_t peak_memo = 0;
  double seconds = 0;
  std::map<std::string, uint64_t> declines, skipped;
  // Elements evaluated per input mode kind (the mode name up to its first parenthesis or slash).
  std::map<std::string, uint64_t> mode_elements;
  // Decided branch condition checks, per input (mode name and input storages): the result (status "holds",
  // "other_side", "undecided", "not_evaluable" or "unavailable") and its evidence.
  std::map<std::string, J> condition_checks;
  double condition_seconds = 0;
  // Witness repairs per mode (repair): the redrawn elements under which every decided condition holds, or none
  // (the repair failed); `repair_reports` says how each ended.
  std::map<std::string, std::optional<ReadLog>> repairs;
  J repair_reports = J::array();
  J candidates_rejected = J::array();  // certified differences whose validity checks failed (first few)
  // Certified ideal-real differences that are no counterexample: the floating label says the hardware outputs are
  // equal ("no"), or the branch scope is unchecked (first few each).
  J ideal_only = J::array(), scope_unchecked = J::array();
  uint64_t labels_yes = 0, labels_no = 0, labels_unknown = 0;
  uint64_t safeguard_certified = 0;  // witnesses confirmed by the safeguard-constant certificate
  J safeguard_checks = J::array();   // the certificate's outcome for the first few unconfirmed candidates
  std::set<std::string> constants;    // guard constants of the boundary modes (first 16)
  // The time one element evaluation is expected to need: an element is not started with less time left (a started
  // evaluation that runs out of time is lost work). Doubled after each evaluation that ran out of time.
  double element_seconds = 0.01;
  J report() const {
    J d = J::object();
    for (const auto &[k, v] : declines) d[k] = v;
    J s = J::object();
    for (const auto &[k, v] : skipped) s[k] = v;
    J m = J::object();
    for (const auto &[k, v] : mode_elements) m[k] = v;
    return {{"families_probed", families_probed}, {"elements", elements}, {"evaluations", evaluations},
            {"elements_compared", compared}, {"raw_evaluations", raw_evaluations}, {"steps", steps},
            {"peak_memo_entries", peak_memo}, {"seconds", seconds}, {"declines", d}, {"skipped", s},
            {"mode_elements", m},
            {"candidates_rejected", candidates_rejected}, {"boundary_constants", constants},
            {"element_seconds", element_seconds}, {"ideal_only_candidates", ideal_only},
            {"scope_unchecked_candidates", scope_unchecked},
            {"branch_condition_checks", [&] {
               J checks = J::array();
               for (const auto &[key, check] : condition_checks) if (checks.size() < 16) checks.push_back(check);
               return checks;
             }()},
            {"branch_condition_seconds", condition_seconds},
            {"witness_repairs", repair_reports},
            {"labels", {{"yes", labels_yes}, {"no", labels_no}, {"unknown", labels_unknown}}},
            {"safeguard_certified", safeguard_certified}, {"safeguard_checks", safeguard_checks}};
  }
};

// Exact output equality on ideal values: two numbers differ when their enclosures are disjoint, an
// infinity differs from a number or the other infinity, and an undefined value (the reference's 0/0 or the
// kernel's) differs from every defined value (a reference 0/0 is the same only where the kernel is
// also undefined). Unknown values never differ.
inline bool certified_different(const V &l, const V &r) {
  if (!l.defined() || !r.defined()) return false;
  if (l.is_nan() || r.is_nan()) return l.is_nan() != r.is_nan();
  if (l.infinite() || r.infinite()) return l.k != r.k;
  return l.hi < r.lo || r.hi < l.lo;
}

class CounterexampleProbe {
public:
  CounterexampleProbe(const Arena &a, const Importer &reference, const Importer &kernel, const J &mapping,
                      const PreparedContext *prepared, const ProbeOptions &options, ProbeState &state,
                      std::function<double()> comparison_elapsed, double comparison_seconds,
                      const std::set<std::pair<std::string, std::string>> *injective)
      : arena_(a), reference_(reference), kernel_(kernel), mapping_(mapping), prepared_(prepared), injective_(injective), options_(options),
        state_(state), elapsed_(std::move(comparison_elapsed)), seconds_(comparison_seconds) {
    if (prepared_ && prepared_->scoped_predicates.configured_count()) disabled_ = "scoped_predicate_assumptions";
  }
  // Whether family j (of `total`) is one of the early probe's sample (the first 4, then every
  // ceil(total / 28)-th), at most early_families. O(1).
  bool early_sample(size_t j, size_t total) const {
    if (!options_.enabled || !disabled_.empty() || state_.early_done.size() >= options_.early_families) return false;
    if (state_.early_done.contains(j)) return false;
    const size_t stride = std::max<size_t>(1, (total + 27) / 28);
    return j < 4 || j % stride == 0;
  }
  bool targeted_wanted(size_t j) const {
    return options_.enabled && disabled_.empty() && !state_.targeted_done.contains(j) &&
           state_.targeted_done.size() < options_.targeted_families;
  }
  // Probes family j. `premise_used`: its import dropped a +-MAX operand under the floating range
  // premise, which the probe then checks on the raw documents. Throws CounterexampleFound.
  void run(size_t j, const J &out, const J &reference_family, const J &kernel_family, Id reference_value, Id kernel_value, bool targeted, bool premise_used) {
    if (reference_value == invalid || kernel_value == invalid) return;
    (targeted ? state_.targeted_done : state_.early_done).insert(j);
    const auto started = std::chrono::steady_clock::now();
    run_started_ = started;
    in_run_ = true;
    refine_until_.reset();
    struct Account {
      ProbeState &s; std::chrono::steady_clock::time_point t0; bool &active;
      ~Account() { s.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); active = false; }
    } account{state_, started, in_run_};
    if (left_seconds() < state_.element_seconds) { ++state_.skipped["time_share"]; return; }
    ++state_.families_probed;
    // Output coordinate variables of the family (Importer::family_environment: "output:<axis>").
    std::map<Id, size_t> vars;
    for (Id root : {reference_value, kernel_value})
      for (Id v : arena_.nodes[root].free) {
        const auto &tag = arena_.nodes[v].tag;
        if (arena_.nodes[v].op != "var" || !tag.starts_with("output:")) { ++state_.declines["root_free_binder"]; return; }
        vars[v] = size_t(std::stoul(tag.substr(7)));
      }
    std::vector<Z> shape;
    for (const auto &x : out.at("shape")) shape.push_back(jq(x).numerator());
    const auto elements = sample_elements(shape, targeted ? options_.targeted_elements : options_.early_elements, j);
    const auto modes = probe_modes(reference_value, kernel_value, targeted);
    // The first certified counterexample ends the comparison. One whose floating label is not "yes" (an
    // ideal-real difference the floating evaluation does not confirm) is kept while this family's remaining
    // modes and elements look for a floating-certified one (at most 8 labelled candidates, so that the inputs
    // clearly past a guard constant follow the exact collision); the best is reported.
    std::optional<J> best;
    std::optional<J> fallback;  // a certified ideal-real difference whose floating label is "no"
    size_t labelled = 0, further_labelled = 0;
    std::set<std::string> failed_modes;  // modes whose input fails a decided branch condition
    // Per mode, the largest relative gap of its candidates whose floating label stayed unknown.
    std::map<size_t, double> unknown_gap;
    enum class Next { element, mode, family };
    // One output element of one mode's input. `further`: one of the further elements below (not counted
    // against the 8 labelled candidates).
    const auto consider = [&](size_t m, const std::vector<Z> &element, bool further) -> Next {
      const auto &mode = modes[m];
      if (failed_modes.contains(mode.name())) return Next::mode;
      if (left_seconds() < (refine_until_ ? 0.0 : state_.element_seconds)) { ++state_.skipped["time_share"]; return Next::mode; }
      if (!further && labelled >= 8) return Next::mode;
      try {
        auto found = try_element(j, reference_family, kernel_family, reference_value, kernel_value, vars, element, mode, targeted, premise_used);
        if (!found) return Next::element;
        if (found->value("status", "") == "scope_unchecked") {
          // No witness while the branch scope is unchecked: recorded. Without conditions this family is left;
          // with them the check failed for this mode's input (every element of the mode reads the same input),
          // so the family goes on with its other modes.
          if (state_.scope_unchecked.size() < 4) state_.scope_unchecked.push_back(std::move(*found));
          if (!checks_conditions()) return Next::family;
          failed_modes.insert(mode.name());
          return Next::mode;
        }
        ++(further ? further_labelled : labelled);
        if (further_labelled) (*found)["further_elements_labelled"] = further_labelled;
        const std::string label = (*found)["differs_in_floating"];
        if (label == "yes") { ++state_.labels_yes; throw CounterexampleFound(std::move(*found)); }
        if ((*found).contains("safeguard_certificate")) {
          // An ideal-real difference certified as caused by a kernel-side safeguard constant.
          ++state_.labels_unknown; ++state_.safeguard_certified;
          throw CounterexampleFound(std::move(*found));
        }
        if (label == "no") {
          // Equal hardware outputs: still a certified ideal-real difference, a finding; kept as the fallback witness
          // while a floating-confirmed or undecided one is looked for.
          ++state_.labels_no;
          if (!fallback) fallback = *found;
          if (state_.ideal_only.size() < 4) state_.ideal_only.push_back(std::move(*found));
          return Next::element;
        }
        ++state_.labels_unknown;
        const double gap = (*found).value("relative_gap", 0.0);
        if (!unknown_gap.contains(m) || gap > unknown_gap[m]) unknown_gap[m] = gap;
        // Among candidates the floating evaluation does not decide, the one with the largest relative gap
        // between the two ideal values (the most informative witness).
        if (!best || gap > (*best).value("relative_gap", 0.0)) best = std::move(found);
      } catch (const CounterexampleFound &) {
        throw;
      } catch (const std::bad_alloc &) {
        ++state_.declines["probe_allocation_failed"];
        return Next::mode;
      } catch (const std::exception &e) {
        ++state_.declines[std::string("probe_exception:") + e.what()];
      }
      return Next::element;
    };
    for (size_t m = 0; m < modes.size(); ++m)
      for (const auto &element : elements) {
        const Next next = consider(m, element, false);
        if (next == Next::family) return;
        if (next == Next::mode) break;
      }
    // Further elements. A certified ideal-real difference whose floating label stays
    // unknown may sit at an output element where both hardware values round alike (e.g. both underflow to zero),
    // while other elements of the same input differ in floating too (e.g. 2^-128 / n against e^-128 / n both
    // underflow, while 2^-64 / n against e^-64 / n differ). So
    // each such mode's input is labelled at up to `further_elements` more output elements (the continuation of the
    // same deterministic element sample), modes in decreasing order of their unknown candidates' relative gap; the
    // first label "yes" is the witness. An exact search over more elements of inputs already drawn: no new reading,
    // no input change; bounded by the refinement window like the labels above.
    if (best && options_.further_elements > 0) {
      const size_t base = targeted ? options_.targeted_elements : options_.early_elements;
      const auto more = sample_elements(shape, base + options_.further_elements, j);  // `elements` is its prefix
      std::vector<std::pair<double, size_t>> order;
      for (const auto &[m, gap] : unknown_gap) order.push_back({gap, m});
      std::stable_sort(order.begin(), order.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
      for (const auto &entry : order)
        for (size_t k = elements.size(); k < more.size(); ++k) {
          const Next next = consider(entry.second, more[k], true);
          if (next == Next::family) return;
          if (next == Next::mode) break;
        }
    }
    if (!best && fallback) best = std::move(fallback);
    if (best) {
      (*best)["labelled_candidates"] = labelled;
      if (further_labelled) (*best)["further_elements_labelled"] = further_labelled;
      throw CounterexampleFound(std::move(*best));
    }
  }

private:
  const Arena &arena_;
  const Importer &reference_, &kernel_;
  const J &mapping_;
  const PreparedContext *prepared_;
  const std::set<std::pair<std::string, std::string>> *injective_;
  // The safeguard certificate's step 1 per (reference root, kernel root): the failure reason ("" when found) and
  // the kernel-side safeguard constants.
  std::map<std::pair<Id, Id>, std::pair<std::string, std::set<Q>>> safeguard_constants_;
  const ProbeOptions &options_;
  ProbeState &state_;
  std::function<double()> elapsed_;
  double seconds_;
  std::string disabled_;

  // Probe time left: the share of the comparison so far (the current run included), and never past 2 s before
  // the comparison's time limit.
  std::chrono::steady_clock::time_point run_started_{};
  bool in_run_ = false;
  std::optional<std::chrono::steady_clock::time_point> refine_until_;
  double left_seconds() const {
    const double now = elapsed_();
    if (refine_until_)
      return std::min(std::chrono::duration<double>(*refine_until_ - std::chrono::steady_clock::now()).count(),
                      seconds_ - now - 2.0);
    const double current = in_run_ ? std::chrono::duration<double>(std::chrono::steady_clock::now() - run_started_).count() : 0.0;
    return std::min(options_.time_floor + options_.time_share * now - state_.seconds - current, seconds_ - now - 2.0);
  }
  bool allowance() const { return left_seconds() > 0; }
  EvalLimits limits(bool targeted) const {
    EvalLimits l;
    l.steps = targeted ? options_.targeted_steps : options_.early_steps;
    l.memo_entries = options_.memo_entries;
    const double left = std::max(0.0, left_seconds());
    l.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(int64_t(left * 1000) + 1);
    return l;
  }
  static std::vector<std::vector<Z>> sample_elements(const std::vector<Z> &shape, size_t count, size_t family) {
    std::vector<std::vector<Z>> result;
    result.emplace_back(shape.size(), Z(0));
    uint64_t state = mix64(0x51ed270b27a1c9b3ULL + family);
    for (size_t k = 1; k < count; ++k) {
      std::vector<Z> e;
      for (const auto &n : shape) { state = mix64(state); e.push_back(n <= 1 ? Z(0) : Z(state) % n); }
      if (k == 1) for (size_t i = 0; i < shape.size(); ++i) e[i] = shape[i] - 1;  // the last element
      if (std::find(result.begin(), result.end(), e) == result.end()) result.push_back(std::move(e));
    }
    return result;
  }
  // The guard constants of both roots: constants compared, selected, clamped, maximized with, or added to a
  // value (a constant term of a sum); nonzero, magnitude at least 2^8, largest first, guards before additive
  // terms; at most 4. One bounded walk over the roots' cones (200,000 nodes).
  std::vector<Q> guard_constants(Id reference_value, Id kernel_value) const {
    std::map<Q, int> found;  // |c| -> priority (2 guard, 1 additive); the signed value kept below
    std::map<Q, Q> signed_value;
    std::vector<Id> todo{reference_value, kernel_value};
    std::unordered_set<Id> seen;
    const auto add = [&](const Q &c, int priority) {
      const Q m = c < 0 ? -c : c;
      if (m < Q(256) || m > Q(pow2(128))) return;
      auto &p = found[m];
      if (priority > p) { p = priority; signed_value[m] = c; }
    };
    while (!todo.empty() && seen.size() < 200000) {
      const Id x = todo.back(); todo.pop_back();
      if (!seen.insert(x).second) continue;
      const auto &n = arena_.nodes[x];
      const auto constant = [&](Id y) -> std::optional<Q> {
        if (arena_.nodes[y].op == "const") return arena_.nodes[y].data[0];
        return std::nullopt;
      };
      if (n.op == "compare" || n.op == "max" || n.op == "masked_max")
        for (Id y : n.args) if (auto c = constant(y)) add(*c, 2);
      if (n.op == "select" && n.args.size() == 3)
        for (size_t k = 1; k < 3; ++k) if (auto c = constant(n.args[k])) add(*c, 2);
      if (n.op == "clamp") for (const auto &c : n.data) add(c, 2);
      if (n.op == "add" && n.args.size() >= 2)
        for (size_t k = 0; k < n.args.size(); ++k) if (n.args[k] == arena_.one) add(n.data[k], 1);
      for (Id y : n.args) todo.push_back(y);
    }
    std::vector<std::pair<std::pair<int, Q>, Q>> ordered;
    for (const auto &[m, p] : found) ordered.push_back({{p, m}, signed_value[m]});
    std::sort(ordered.begin(), ordered.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
    std::vector<Q> result;
    for (const auto &[key, c] : ordered) { if (result.size() == 4) break; result.push_back(c); }
    return result;
  }
  // Dot targets: for an equality guard of a value E with a constant c (|c| an integer multiple of a power of
  // two with at most `count` binary digits), the first Sum fold under E whose element multiplies two input reads
  // indexed by the fold's binder. One bounded walk per guard (50,000 nodes). See Mode::DotTarget.
  std::vector<Mode> dot_targets(Id reference_value, Id kernel_value) const {
    std::vector<Mode> result;
    std::vector<std::pair<Id, Q>> guards;
    {
      std::vector<Id> todo{reference_value, kernel_value};
      std::unordered_set<Id> seen;
      while (!todo.empty() && seen.size() < 200000 && guards.size() < 8) {
        const Id x = todo.back(); todo.pop_back();
        if (!seen.insert(x).second) continue;
        const auto &n = arena_.nodes[x];
        if (n.op == "compare" && (n.tag == "eq" || n.tag == "ne") && n.args.size() == 2)
          for (int k = 0; k < 2; ++k)
            if (arena_.nodes[n.args[k]].op == "const" && arena_.nodes[n.args[1 - k]].op != "const" && arena_.nodes[n.args[k]].data[0] != 0)
              guards.emplace_back(n.args[1 - k], arena_.nodes[n.args[k]].data[0]);
        for (Id y : n.args) todo.push_back(y);
      }
    }
    std::set<std::string> made;
    for (const auto &[root, c] : guards) {
      std::vector<Id> todo{root};
      std::unordered_set<Id> seen;
      while (!todo.empty() && seen.size() < 50000) {
        const Id x = todo.back(); todo.pop_back();
        if (!seen.insert(x).second) continue;
        const auto &n = arena_.nodes[x];
        if (n.op == "fold" && n.tag == "Sum" && n.args.size() == 2) {
          const Id var = n.data[0].numerator().convert_to<Id>();
          const Z count = n.data[1].numerator();
          const auto &e = arena_.nodes[n.args[1]];
          std::vector<std::pair<std::string, size_t>> reads;
          if (e.op == "mul")
            for (Id f : e.args) {
              const auto &r = arena_.nodes[f];
              if (r.op != "read" || r.tag.find("\nreal:") == std::string::npos) continue;
              for (size_t axis = 0; axis < r.args.size(); ++axis)
                if (r.args[axis] == var) { reads.emplace_back(r.tag.substr(0, r.tag.find('\n')), axis); break; }
            }
          if (reads.size() >= 2 && reads[0].first != reads[1].first) {
            // |c| / scalar as m 2^e with m odd: its binary digits, at most `count` of them.
            const Q scalar = e.data.empty() ? Q(1) : e.data[0];
            const Q target = c / scalar;
            Q magnitude = target < 0 ? -target : target;
            const Z &den = magnitude.denominator();
            if ((den & (den - 1)) == 0) {
              Z num = magnitude.numerator();
              const long shift = -(long(zbits(den)) - 1);
              std::vector<Q> a_digits, b_digits;
              for (long bit = 0; num != 0; ++bit, num >>= 1)
                if ((num & 1) != 0) {
                  const long k = bit + shift;
                  a_digits.push_back(pow2_signed(k));
                  b_digits.push_back(target < 0 ? Q(-1) : Q(1));
                }
              const std::string key = str(c) + reads[0].first + reads[1].first;
              if (!a_digits.empty() && Z(a_digits.size()) <= count && made.insert(key).second) {
                Mode m;
                m.kind = Mode::DotTarget; m.seed = 201 + result.size(); m.constant = c;
                m.a_input = reads[0].first; m.a_axis = reads[0].second; m.a_digits = std::move(a_digits);
                m.b_input = reads[1].first; m.b_axis = reads[1].second; m.b_digits = std::move(b_digits);
                result.push_back(std::move(m));
              }
            }
            break;
          }
        }
        for (Id y : n.args) todo.push_back(y);
      }
      if (result.size() >= 2) break;
    }
    return result;
  }
  // The saturation constants of both roots: the ends of a clamp (a satfinite conversion's
  // range), magnitude in [2^8, 2^128], largest first, at most 2. One bounded walk over the roots' cones (200,000
  // nodes).
  std::vector<Q> saturation_constants(Id reference_value, Id kernel_value) const {
    std::set<Q> found;
    std::vector<Id> todo{reference_value, kernel_value};
    std::unordered_set<Id> seen;
    while (!todo.empty() && seen.size() < 200000) {
      const Id x = todo.back(); todo.pop_back();
      if (!seen.insert(x).second) continue;
      const auto &n = arena_.nodes[x];
      if (n.op == "clamp")
        for (const auto &c : n.data) {
          const Q m = c < 0 ? -c : c;
          if (m >= Q(256) && m <= Q(pow2(128))) found.insert(m);
        }
      for (Id y : n.args) todo.push_back(y);
    }
    std::vector<Q> result(found.rbegin(), found.rend());
    if (result.size() > 2) result.resize(2);
    return result;
  }
  // Predicate inputs: integer inputs the roots compare with 0 (a key mask `mask != 0`, a
  // flag), with the axes of such a read indexed by a reduction binder first (a Fold variable; all axes of extent > 1
  // when none is). One bounded walk over the roots' cones (200,000 nodes). Each axis gives OneHot modes that keep only
  // the last element of each period (the whole axis and power-of-two parts of it), then only the first element:
  // the other blocks of the reduction are then wholly masked (the empty-block case of blocked online reductions).
  // At most 6 modes.
  std::vector<Mode> one_hot_modes(Id reference_value, Id kernel_value) const {
    std::vector<Mode> result;
    InputModel model(mapping_, prepared_, injective_);
    std::vector<Id> todo{reference_value, kernel_value};
    std::unordered_set<Id> seen;
    std::set<std::pair<std::string, size_t>> made;
    const auto integer_read = [&](Id x) -> std::optional<Id> {
      // The read itself (a typed `read`, or the raw bits `readbits` of an unsigned / bool element), or a read under
      // one exact integer reinterpretation (word / signed views).
      for (int depth = 0; depth < 2; ++depth) {
        const auto &n = arena_.nodes[x];
        if (n.op == "read" || n.op == "readbits") return x;
        if ((n.op == "word" || n.op == "signed") && !n.args.empty()) { x = n.args[0]; continue; }
        return std::nullopt;
      }
      return std::nullopt;
    };
    const auto is_binder = [&](Id v) { return arena_.nodes[v].op == "var" && !arena_.nodes[v].tag.starts_with("output:"); };
    const auto add_modes = [&](const std::string &input, const std::vector<size_t> &axes, const std::vector<Z> &shape) {
      // Per axis of extent n: the last element of each period n, n / 4, n / 16 (periods of at least 2; the parts
      // when n is a multiple of them), then the first element of the axis; axes in the given order, at most 6 modes.
      for (size_t axis : axes) {
        if (!made.insert({input, axis}).second) continue;
        const Z n = shape[axis];
        std::vector<std::pair<Z, Z>> kept;  // (period, position)
        for (const Z &part : {Z(1), Z(4), Z(16)})
          if (n % part == 0 && n / part >= 2 && (kept.empty() || kept.back().first != n / part)) kept.push_back({n / part, n / part - 1});
        kept.push_back({n, Z(0)});
        for (const auto &[period, position] : kept) {
          if (result.size() >= 6) return;
          Mode m;
          m.kind = Mode::OneHot; m.seed = 401 + result.size();
          m.a_input = input; m.a_axis = axis; m.period = period; m.position = position;
          result.push_back(std::move(m));
        }
      }
    };
    while (!todo.empty() && seen.size() < 200000 && result.size() < 6) {
      const Id x = todo.back(); todo.pop_back();
      if (!seen.insert(x).second) continue;
      const auto &n = arena_.nodes[x];
      if (n.op == "compare" && n.args.size() == 2)
        for (int k = 0; k < 2; ++k) {
          const auto &c = arena_.nodes[n.args[1 - k]];
          if (c.op != "const" || c.data.empty() || c.data[0] != 0) continue;
          const auto r = integer_read(n.args[k]);
          if (!r) continue;
          const auto &read = arena_.nodes[*r];
          std::vector<size_t> axes, others;
          if (read.op == "read") {
            const auto split = read.tag.find('\n');
            if (split == std::string::npos) continue;
            const std::string input = read.tag.substr(0, split);
            const auto *in = model.input(input);
            if (!in || in->injective || in->shape.size() != read.args.size()) continue;
            std::string type = read.tag.substr(split + 1);
            if (type.starts_with("real:")) type = type.substr(5);
            const std::string storage = in->storage.empty() ? type : in->storage;
            if (storage != "pred" && !integer_type(storage)) continue;
            for (size_t axis = 0; axis < read.args.size(); ++axis) {
              if (in->shape[axis] <= 1) continue;
              bool reduction = false;
              for (Id v : arena_.nodes[read.args[axis]].free) reduction = reduction || is_binder(v);
              (reduction ? axes : others).push_back(axis);
            }
            if (axes.empty()) axes = others;
            add_modes(input, axes, in->shape);
          } else {
            // readbits(address, width): the raw bytes of an unsigned or bool element through a side's layout. A
            // binder whose coefficient in the address equals an axis's stride indexes that axis by a reduction.
            if (read.args.size() != 1 || read.data.empty()) continue;
            std::optional<std::pair<std::string, Layout>> located;
            if (read.tag.starts_with("canonical:")) {
              const std::string shared = read.tag.substr(10);
              if (auto l = model.canonical_layout(shared)) located = std::pair(shared, *l);
            } else located = model.raw_layout(read.tag);
            if (!located) continue;
            const auto &[input, layout] = *located;
            const auto *in = model.input(input);
            if (!in || in->injective || read.data[0] > Q(layout.element_bytes * 8)) continue;
            std::set<Z> strides;
            const auto &address = arena_.nodes[read.args[0]];
            if (address.op == "add")
              for (size_t i = 0; i < address.args.size() && i < address.data.size(); ++i)
                if (is_binder(address.args[i]) && address.data[i].denominator() == 1) strides.insert(boost::multiprecision::abs(address.data[i].numerator()));
            for (size_t axis = 0; axis < layout.shape.size(); ++axis) {
              if (layout.shape[axis] <= 1) continue;
              (strides.contains(layout.source_strides[axis]) ? axes : others).push_back(axis);
            }
            if (axes.empty()) axes = others;
            add_modes(input, axes, layout.shape);
          }
        }
      for (Id y : n.args) todo.push_back(y);
    }
    return result;
  }
  // Dominant-element modes: every reduction line of a floating input holds exactly one
  // large element, at the first, the last and the middle position of the input's outermost reduction axis (the axis
  // of largest stride among those a read indexes by a reduction binder, a Fold variable); floating inputs no read
  // indexes by a binder hold the magnitude everywhere. The magnitude is the smallest power of two at least
  // 2 sqrt|c| for the first guard constant c (products of two inputs, a dot product's score, pass c by a factor of
  // 4: an additive -10^6 key mask is then beaten by a masked key), then at least 2 |c|; without a guard constant
  // 2^8. A magnitude the storage
  // format cannot hold is not drawn. One bounded walk over the roots' cones (200,000 nodes); at most `limit` modes.
  std::vector<Mode> dominant_modes(Id reference_value, Id kernel_value, const std::vector<Q> &constants, size_t limit) const {
    std::vector<Mode> result;
    InputModel model(mapping_, prepared_, injective_);
    std::map<std::string, std::set<size_t>> axes;  // floating input -> binder-indexed axes
    std::vector<Id> todo{reference_value, kernel_value};
    std::unordered_set<Id> seen;
    while (!todo.empty() && seen.size() < 200000) {
      const Id x = todo.back(); todo.pop_back();
      if (!seen.insert(x).second) continue;
      const auto &n = arena_.nodes[x];
      if (n.op == "read") {
        const auto split = n.tag.find('\n');
        const std::string input = split == std::string::npos ? std::string() : n.tag.substr(0, split);
        const auto *in = model.input(input);
        if (in && in->shape.size() == n.args.size() && !in->storage.empty() && float_format(in->storage)) {
          auto &found = axes[input];
          for (size_t axis = 0; axis < n.args.size(); ++axis)
            for (Id v : arena_.nodes[n.args[axis]].free)
              if (arena_.nodes[v].op == "var" && !arena_.nodes[v].tag.starts_with("output:") && in->shape[axis] > 1) found.insert(axis);
        }
      }
      for (Id y : n.args) todo.push_back(y);
    }
    std::map<std::string, size_t> chosen;
    for (const auto &[input, set] : axes) {
      if (set.empty()) continue;
      const auto layout = model.canonical_layout(input);
      size_t best = *set.begin();
      if (layout)
        for (size_t axis : set)
          if (axis < layout->source_strides.size() && layout->source_strides[axis] > layout->source_strides[best]) best = axis;
      chosen[input] = best;
    }
    if (chosen.empty()) return result;
    // Without a guard constant: 2^8 (the guard constants' own lower magnitude), dominant over unit elements.
    const Q c = constants.empty() ? Q(64) : constants.front() < 0 ? -constants.front() : constants.front();
    // The smallest power of two at least v.
    const auto power_at_least = [](const Q &v) {
      Q p(1);
      while (p < v) p *= 2;
      while (p / 2 >= v && p > 1) p /= 2;
      return p;
    };
    Q sqrt_floor = 1;
    {
      const Z r = boost::multiprecision::sqrt(floor_q(c) + 1);
      sqrt_floor = Q(r + 1);  // at least sqrt|c|
    }
    uint64_t seed = 601;
    const std::vector<Q> magnitudes = constants.empty() ? std::vector<Q>{Q(256)}
                                                        : std::vector<Q>{power_at_least(2 * sqrt_floor), power_at_least(2 * c)};
    for (const Q &magnitude : magnitudes)
      for (int where : {0, 1, 2}) {
        if (result.size() >= limit) return result;
        Mode m{Mode::Dominant, seed++, magnitude};
        m.dominant_axes = chosen;
        m.where = where;
        result.push_back(std::move(m));
      }
    return result;
  }
  // Restricted boundary modes: the constant's far side (Beyond) for one floating input
  // at a time, the others ordinary (RandomUnit): a guard on a combination (a biased score below a blanking value)
  // is met by one input while the others keep their usual magnitudes. At most `limit` modes.
  std::vector<Mode> restricted_modes(const std::vector<Q> &constants, size_t limit) const {
    std::vector<Mode> result;
    if (constants.empty()) return result;
    InputModel model(mapping_, prepared_, injective_);
    std::vector<std::string> floats;
    for (const auto &[name, in] : model.inputs())
      if (!in.storage.empty() && float_format(in.storage) && !in.injective) floats.push_back(name);
    if (floats.size() < 2) return result;  // with one floating input the unrestricted mode is the same
    uint64_t seed = 501;
    for (const auto &c : constants)
      for (const auto &input : floats) {
        if (result.size() >= limit) return result;
        Mode m{Mode::Beyond, seed++, c};
        m.only_input = input;
        result.push_back(std::move(m));
      }
    return result;
  }
  // Constant tensors (Mode::Constant): every floating input a unit constant, then each
  // floating input in turn tiny (2^-24) with the others unit constants; at most 1 + `tiny` modes. `positive`: every
  // value positive (the natural constant for probabilities, normalized weights, scales); else signs drawn per input.
  std::vector<Mode> constant_modes(uint64_t seed, size_t tiny, bool positive) const {
    std::vector<Mode> result;
    result.push_back({Mode::Constant, seed, Q(0)});
    result.back().positive = positive;
    InputModel model(mapping_, prepared_, injective_);
    for (const auto &[name, in] : model.inputs()) {
      if (result.size() > tiny) break;
      if (in.storage.empty() || !float_format(in.storage) || in.injective) continue;
      Mode m{Mode::Constant, seed + result.size(), Q(0)};
      m.only_input = name;
      m.positive = positive;
      result.push_back(std::move(m));
    }
    return result;
  }
  std::vector<Mode> probe_modes(Id reference_value, Id kernel_value, bool targeted) {
    std::vector<Mode> modes;
    modes.push_back({Mode::RandomUnit, 1, Q(0)});
    // Predicate inputs one-hot: in the early probe right after the first random input
    // (few, and decisive for masked blocked reductions; the early probe's time share may not reach later modes), in
    // the targeted probe after the earlier modes.
    const auto one_hot = one_hot_modes(reference_value, kernel_value);
    if (!targeted) for (const auto &m : one_hot) modes.push_back(m);
    const auto constants = guard_constants(reference_value, kernel_value);
    for (const auto &c : constants) if (state_.constants.size() < 16) state_.constants.insert(str(c));
    // The saturation windows: every float element between a clamp constant and its format's largest finite value
    // (Mode::Gap; formats without such a window draw random_unit).
    const auto saturation = saturation_constants(reference_value, kernel_value);
    // Clearly past a guard constant (Mode::Past): at |c| (1 + 2^-15), eight times the widened relative bounds the
    // floating label gives a non-.approx PTX intrinsic (2^-20) on a synthesized node (2^-18), then 1.5 |c| and 2 |c|
    // (an .approx operation is exact in the label).
    const auto past = [](uint64_t seed, const Q &c, const Q &factor) {
      Mode m{Mode::Past, seed, c};
      m.factor = factor;
      return m;
    };
    const Q margin = Q(1) + Q(Z(1), pow2(15));
    // Constant and restricted modes also run in the early probe: a comparison whose first
    // round does not end within its limit (a timeout) never reaches the targeted probe.
    if (!targeted) {
      if (!constants.empty()) {
        modes.push_back({Mode::Collision, 11, constants.front()});
        modes.push_back(past(12, constants.front(), margin));
        modes.push_back(past(13, constants.front(), Q(Z(3), Z(2))));
      } else modes.push_back({Mode::RandomWide, 2, Q(0)});
      if (!saturation.empty()) modes.push_back({Mode::Gap, 21, saturation.front()});
      // Dominant elements (Mode::Dominant): the square-root magnitude at the first, last and middle positions.
      for (auto &m : dominant_modes(reference_value, kernel_value, constants, 3)) modes.push_back(std::move(m));
      // Constant tensors (Mode::Constant), positive: all unit constants, then one tiny input at a time.
      for (auto &m : constant_modes(31, 3, true)) modes.push_back(std::move(m));
      // The far side and the square-root magnitude of the first two guard constants (a constant beyond the storage
      // format's range, e.g. a -1e6 additive mask on f16 inputs, is reached through products of inputs near its
      // square root), then the far side of the first for one input at a time.
      for (size_t k = 0; k < constants.size() && k < 2; ++k) {
        modes.push_back({Mode::Beyond, 14 + 2 * k, constants[k]});
        modes.push_back({Mode::Sqrt, 15 + 2 * k, constants[k]});
      }
      if (!constants.empty())
        for (auto &m : restricted_modes({constants.front()}, 4)) modes.push_back(std::move(m));
      // The dot-product targets of equality guards (a sentinel met by a raw dot product).
      for (auto &m : dot_targets(reference_value, kernel_value)) modes.push_back(std::move(m));
      return modes;
    }
    modes.push_back({Mode::RandomWide, 2, Q(0)});
    modes.push_back({Mode::RandomUnit, 3, Q(0)});
    uint64_t gap_seed = 301;
    for (const auto &c : saturation) {
      modes.push_back({Mode::Gap, gap_seed++, c});
      modes.push_back({Mode::Gap, gap_seed++, c});
    }
    for (auto &m : dot_targets(reference_value, kernel_value)) modes.push_back(std::move(m));
    uint64_t seed = 101;
    for (const auto &c : constants) {
      modes.push_back({Mode::Collision, seed++, c});
      modes.push_back({Mode::Collision, seed++, c});
      modes.push_back(past(seed++, c, margin));
      modes.push_back(past(seed++, c, Q(Z(3), Z(2))));
      modes.push_back(past(seed++, c, Q(2)));
      modes.push_back({Mode::Beyond, seed++, c});
      modes.push_back({Mode::Near, seed++, c});
      modes.push_back({Mode::Sqrt, seed++, c});
    }
    // Predicate inputs one-hot, dominant elements, constant tensors, restricted far sides.
    for (const auto &m : one_hot) modes.push_back(m);
    for (auto &m : dominant_modes(reference_value, kernel_value, constants, 6)) modes.push_back(std::move(m));
    for (auto &m : constant_modes(41, 4, false)) modes.push_back(std::move(m));
    for (auto &m : restricted_modes(constants, 8)) modes.push_back(std::move(m));
    return modes;
  }
  // Whether certified differences are checked against decided branch conditions: the scope is the input's user
  // branch decisions only (data-branch decisions are never checked) and conditions were captured.
  bool checks_conditions() const {
    return options_.conditions && options_.scope_unchecked == "user_branch_decisions";
  }
  // Every decided branch condition at the input of `mode`. Each entry (one dynamic visit
  // of a decided branch in the launch) is evaluated on the condition document with the ideal-real semantics and
  // with the floating semantics of the label (RawEval); both must give exactly the predicate value of the decided
  // side. The first entry that does not is reported: "other_side" when either evaluation certainly gives the other
  // value, "undecided" when neither decides, "not_evaluable" when an evaluation declines (e.g. a read outside a
  // declared input), "unavailable" when the capture is incomplete. Memoized per input (mode name and the input
  // storages, which fix every element's bits). Cost: O(entries + condition graph) per input (one memo per
  // semantics: the entries share their nodes), within condition_steps and condition_seconds.
  J check_conditions(const Mode &mode, InputModel &inputs) {
    std::string key = mode.name() + "\nrepaired:" + std::to_string(inputs.overrides.size());
    for (const auto &[name, in] : inputs.inputs()) key += "\n" + name + ":" + in.storage;
    if (auto found = state_.condition_checks.find(key); found != state_.condition_checks.end()) return found->second;
    const auto started = std::chrono::steady_clock::now();
    const auto &c = *options_.conditions;
    J result{{"mode", mode.name()}, {"entries", c.entries.size()}, {"capture", c.statistics}};
    const auto fail = [&](const std::string &status, const ConditionSet::Entry *e, J details) {
      result["status"] = status;
      if (e) {
        result["first_failure"] = {{"line", e->line}, {"decision", e->decision}, {"cta", e->cta}, {"thread", e->thread},
                                   {"visit", e->visit}, {"member", e->member}, {"decided_predicate", e->required}};
        for (auto it = details.begin(); it != details.end(); ++it) result["first_failure"][it.key()] = it.value();
      }
    };
    if (!c.unavailable.empty()) fail("unavailable", nullptr, {}), result["reason"] = c.unavailable;
    else if (!mapping_.contains("right_inputs")) fail("unavailable", nullptr, {}), result["reason"] = "no_kernel_inputs";
    else {
      const RawSide side = condition_side();
      EvalLimits limits;
      limits.steps = options_.condition_steps;
      limits.memo_entries = std::max<size_t>(options_.memo_entries, 4 * c.document.nodes.size());
      const double window = std::min(options_.condition_seconds, seconds_ - elapsed_() - 2.0);
      limits.deadline = started + std::chrono::milliseconds(int64_t(std::max(0.0, window) * 1000) + 1);
      std::optional<RawEval> ideal, floating;
      ideal.emplace(side, inputs, mode, RawEval::Mode::Ideal, limits);
      floating.emplace(side, inputs, mode, RawEval::Mode::Floating, limits);
      std::set<uint64_t> lines;
      bool holds = true;
      for (const auto &e : c.entries) {
        int t[2] = {2, 2};
        std::string declined;
        for (int k = 0; k < 2 && declined.empty(); ++k) {
          try {
            t[k] = truth((k ? *floating : *ideal).scalar(e.value));
          } catch (const Decline &d) { declined = std::string(k ? "floating: " : "ideal: ") + d.reason; }
        }
        const int want = e.required ? 1 : 0;
        if (!declined.empty()) { fail("not_evaluable", &e, {{"reason", declined}}); holds = false; break; }
        if (t[0] == want && t[1] == want) { lines.insert(e.line); continue; }
        const J values{{"ideal", t[0]}, {"floating", t[1]}};
        if (t[0] == 1 - want || t[1] == 1 - want) fail("other_side", &e, {{"truth", values}});
        else fail("undecided", &e, {{"truth", values}});
        holds = false;
        break;
      }
      if (holds) {
        result["status"] = "holds";
        result["lines"] = lines;
      }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    result["seconds"] = seconds;
    state_.condition_seconds += seconds;
    state_.condition_checks.emplace(key, result);
    return result;
  }
  // The condition document as a raw side (the kernel's allocation names).
  RawSide condition_side() const {
    const auto &c = *options_.conditions;
    RawSide side;
    side.nodes = &c.document.nodes; side.meta = &c.document.meta; side.inputs = &mapping_.at("right_inputs");
    side.free = &c.free; side.kernel = true; side.side = "right";
    return side;
  }
  // Witness repair: a certified difference at an input where some decided condition fails
  // may come from elements the failing conditions do not share with the witness (another row's index, another
  // batch's flag). Each round evaluates every condition on the current input (the mode's draws plus the redrawn
  // elements) and, for each failing condition (at most 4096 per round), records the elements it reads and redraws
  // them with the same generator under up to 8 new seeds, keeping the first draw under which that condition holds
  // (each draw stays valid: storage, declared range; fixed and injective inputs are never redrawn: the repair then
  // fails). It ends when every condition holds (the redrawn elements are returned), after 8 rounds, when a round
  // does not reduce the failing conditions twice in a row, at 65,536 redrawn elements, or at its time window (the
  // probe's remaining share, at least 0.5 s, at most 10 s). The caller then evaluates the witness again on the
  // repaired input from the start (both sides, the label and every condition): the repair only proposes an input.
  // At most 2 repairs per comparison. Cost per round: O(entries + condition graph) plus at most 8 evaluations of
  // each failing condition's cone.
  std::optional<ReadLog> repair(const Mode &mode, const InputModel &witness) {
    const auto started = std::chrono::steady_clock::now();
    const auto &c = *options_.conditions;
    const double window = std::min({10.0, std::max(0.5, left_seconds()), seconds_ - elapsed_() - 2.0});
    EvalLimits limits;
    limits.steps = options_.condition_steps;
    limits.memo_entries = std::max<size_t>(options_.memo_entries, 4 * c.document.nodes.size());
    limits.deadline = started + std::chrono::milliseconds(int64_t(std::max(0.0, window) * 1000) + 1);
    const RawSide side = condition_side();
    ReadLog redrawn;
    J record{{"mode", mode.name()}};
    const auto finish = [&](const std::string &status, std::optional<ReadLog> result) {
      record["status"] = status;
      record["redrawn_elements"] = redrawn.size();
      record["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
      state_.condition_seconds += record["seconds"].get<double>();
      if (state_.repair_reports.size() < 16) state_.repair_reports.push_back(record);
      return result;
    };
    if (state_.repairs.size() >= 2) return finish("repair_limit", std::nullopt);
    InputModel current = witness;
    current.log = nullptr;
    const auto holds = [&](const ConditionSet::Entry &e) {
      RawEval ideal(side, current, mode, RawEval::Mode::Ideal, limits);
      RawEval floating(side, current, mode, RawEval::Mode::Floating, limits);
      const int want = e.required ? 1 : 0;
      return truth(ideal.scalar(e.value)) == want && truth(floating.scalar(e.value)) == want;
    };
    try {
      size_t previous = SIZE_MAX, stalled = 0;
      for (int round = 0; round < 8; ++round) {
        current.overrides = redrawn;
        std::vector<const ConditionSet::Entry *> failing;
        {
          RawEval ideal(side, current, mode, RawEval::Mode::Ideal, limits);
          RawEval floating(side, current, mode, RawEval::Mode::Floating, limits);
          for (const auto &e : c.entries) {
            const int want = e.required ? 1 : 0;
            if (truth(ideal.scalar(e.value)) == want && truth(floating.scalar(e.value)) == want) continue;
            failing.push_back(&e);
            if (failing.size() >= 4096) break;
          }
        }
        record["rounds"] = round + 1;
        record["failing"] = failing.size();
        if (failing.empty()) return finish("repaired", redrawn);
        if (failing.size() >= previous && ++stalled >= 2) {
          const auto &e = *failing.front();
          record["first_failing"] = {{"line", e.line}, {"cta", e.cta}, {"thread", e.thread}, {"visit", e.visit},
                                     {"member", e.member}};
          return finish("unrepairable", std::nullopt);
        }
        previous = failing.size();
        for (const auto *e : failing) {
          ReadLog read;
          current.log = &read;
          {
            RawEval one(side, current, mode, RawEval::Mode::Ideal, limits);
            (void)one.scalar(e->value);
          }
          current.log = nullptr;
          std::vector<std::pair<std::string, std::vector<Z>>> elements;
          for (const auto &[key, bits] : read) {
            if (!current.overridable(key.first, key.second)) {
              record["element"] = key.first;
              return finish("fixed_or_injective_element", std::nullopt);
            }
            elements.push_back(key);
          }
          for (uint64_t k = 0; k < 8; ++k) {
            const Mode draw{Mode::RandomUnit, uint64_t(7001 + 8 * round + k), Q(0)};
            for (const auto &key : elements) {
              auto *in = current.input(key.first);
              const auto fresh = in ? current.draw(draw, key.first, key.second, in->storage) : std::nullopt;
              if (!fresh) return finish("not_drawable", std::nullopt);
              redrawn[key] = *fresh;
              current.overrides[key] = *fresh;
            }
            if (redrawn.size() > 65536) return finish("too_many_elements", std::nullopt);
            if (holds(*e)) break;
          }
        }
      }
    } catch (const Decline &d) {
      record["decline"] = d.reason;
      return finish("not_evaluable", std::nullopt);
    }
    return finish("rounds_exhausted", std::nullopt);
  }
  RawSide raw_side(const Importer &side, bool kernel) const {
    RawSide s;
    s.nodes = &side.raw_nodes; s.meta = &side.meta; s.inputs = &side.side_inputs; s.free = &side.free; s.kernel = kernel;
    s.side = kernel ? "right" : "left";
    return s;
  }
  // The safeguard-constant certificate (an ideal-real difference caused by an explicit safeguard constant of the
  // kernel is a finding). For a certified ideal-real difference (kernel value K,
  // reference value R, disjoint) that the floating label does not confirm, it certifies that the difference is the
  // effect of kernel-side additive constants that the reference does not have, on a cone without any idealization:
  //  1. safeguard constants: constant terms c of sums in the kernel root's cone with 0 < |c| < 2^-8 such that no
  //     constant term or constant of the reference root's cone lies within 2^-6 relative of +-c (bounded walks,
  //     200,000 nodes);
  //  2. no idealization: none of the comparison's value-changing readings has applied (its counters of idealized
  //     libm / compiler forms, rounded ln 2 / log2(e) literals, split constants, floating idiom replacements, folded
  //     constants, regrouped saturating sums, hardware readings, dropped range-premise bounds are all zero) and the
  //     witness used no range premise. Approximate operations (read as the exact real operation) and constant
  //     conversions (the hardware-rounded constant) are the defined semantics, read alike in the witness and in the
  //     counterfactual, and do not block;
  //  3. attribution: the kernel evaluated again with those constants scaled by 2^-16 (K') is defined and lies within
  //     2^-8 of the certified gap of R: max |K' - R| <= 2^-8 min |K - R|. Removing the constants removes the
  //     difference; nothing else of the kernel differs from the reference at this input.
  // Exact rational evaluation throughout (the probe's ArenaEval); a failed step leaves the witness unconfirmed. Cost:
  // two bounded walks and one more evaluation of the kernel root, only for an unconfirmed certified difference.
  J safeguard_certificate(size_t j, const J &kernel_family, Id reference_value, Id kernel_value, const std::map<Id, size_t> &vars,
                          const std::vector<Z> &element, const Mode &mode, InputModel &inputs, const V &lv, const V &rv,
                          uint64_t premise_checks, bool targeted) {
    J out{{"family", j}, {"mode", mode.name()}};
    const auto fail = [&](const std::string &why) { out["status"] = "not_certified"; out["reason"] = why; return out; };
    if (!lv.is_num() || !rv.is_num() || !certified_different(lv, rv)) return fail("not_a_numeric_difference");
    // 1. Safeguard constants.
    const Q small(Z(1), pow2(8));
    const auto terms = [&](Id root, bool all_constants) {
      std::set<Q> found;
      std::vector<Id> todo{root};
      std::unordered_set<Id> seen;
      bool complete = true;
      while (!todo.empty()) {
        if (seen.size() >= 200000) { complete = false; break; }
        const Id x = todo.back(); todo.pop_back();
        if (!seen.insert(x).second) continue;
        const auto &n = arena_.nodes[x];
        if (all_constants && n.op == "const" && !n.data.empty()) found.insert(n.data[0]);
        if (n.op == "add")
          for (size_t i = 0; i < n.args.size() && i < n.data.size(); ++i) {
            const auto &m = arena_.nodes[n.args[i]];
            if (m.op == "const" && !m.data.empty()) found.insert(n.data[i] * m.data[0]);
          }
        for (Id y : n.args) todo.push_back(y);
      }
      return std::pair(found, complete);
    };
    // Step 1 depends on the two roots only: computed once per (reference root, kernel root) of this segment.
    auto cached = safeguard_constants_.find({reference_value, kernel_value});
    if (cached == safeguard_constants_.end()) {
      const auto [kernel_terms, kernel_complete] = terms(kernel_value, false);
      const auto [reference_values, reference_complete] = terms(reference_value, true);
      std::set<Q> safeguards;
      std::string missing;
      if (!kernel_complete || !reference_complete) missing = "cone_walk_limit";
      else for (const Q &c : kernel_terms) {
        const Q m = c < 0 ? -c : c;
        if (m == 0 || m >= small) continue;
        // A reference constant within 2^-6 relative of +-c is its counterpart (the same eps spelled in another format,
        // e.g. a binary64 1e-6 against the kernel's binary32 1e-6): not a kernel-side safeguard.
        bool counterpart = false;
        for (const Q &r : reference_values) {
          const Q d = (r < 0 ? -r : r) - m;
          if ((d < 0 ? -d : d) <= m * Q(Z(1), pow2(6))) { counterpart = true; break; }
        }
        if (counterpart) continue;
        safeguards.insert(c);
      }
      if (missing.empty() && safeguards.empty()) missing = "no_kernel_side_safeguard_constant";
      cached = safeguard_constants_.emplace(std::pair(reference_value, kernel_value), std::pair(missing, std::move(safeguards))).first;
    }
    if (!cached->second.first.empty()) return fail(cached->second.first);
    const std::set<Q> &safeguards = cached->second.second;
    J listed = J::array();
    for (const Q &c : safeguards) if (listed.size() < 8) listed.push_back(str(c));
    out["constants"] = listed;
    // 2. No idealization.
    // The .approx and constant-conversion readings do not block; every other value-changing reading does (see
    // step 2 of the certificate above).
    static const std::vector<std::string> readings{
        "fp_idiom_numeric_replacements", "fp_idiom_rounding_instances", "fp_idiom_power_constructions",
        "folded_constant_readings", "range_premise_bounds_dropped", "rounded_low_fraction_identities",
        "hardware_infinities", "saturating_split_fold_regroups", "saturating_split_residue_regroups"};
    for (const auto &[key, count] : arena_.stats)
      if (count && (key.starts_with("ideal_") || std::find(readings.begin(), readings.end(), key) != readings.end()))
        return fail("idealization_applied:" + key);
    if (premise_checks) return fail("range_premise_used");
    // 3. Attribution: the kernel with the safeguard constants scaled by 2^-16.
    const Q factor(Z(1), pow2(16));
    V scaled;
    try {
      ReadLog reads;
      ArenaEval eval(arena_, inputs, mode, limits(true), reads);
      eval.scale_terms(&safeguards, factor);
      for (const auto &[var, axis] : vars) eval.bind(var, element[axis]);
      scaled = eval.eval(kernel_value);
      state_.steps += eval.steps();
    } catch (const Decline &d) { return fail("counterfactual_declined:" + d.reason); }
    (void)targeted;
    if (!scaled.is_num()) return fail("counterfactual_not_numeric");
    const Q gap = lv.hi < rv.lo ? rv.lo - lv.hi : lv.lo - rv.hi;  // min |K - R| (disjoint enclosures)
    const Q far = std::max(scaled.hi - lv.lo, lv.hi - scaled.lo);  // max |K' - R|
    out["gap_lower"] = str(gap);
    out["counterfactual"] = scaled.json();
    out["counterfactual_distance_upper"] = str(far < 0 ? -far : far);
    out["scale"] = "2^-16";
    if (far > gap * Q(Z(1), pow2(8))) return fail("difference_not_attributed");
    out["status"] = "certified";
    out["wording"] = "kernel-side safeguard constant changes the exact result";
    return out;
  }
  std::optional<J> try_element(size_t j, const J &reference_family, const J &kernel_family, Id reference_value, Id kernel_value, const std::map<Id, size_t> &vars,
                   const std::vector<Z> &element, const Mode &mode, bool targeted, bool premise_used) {
    ++state_.elements;
    {
      const auto name = mode.name();
      ++state_.mode_elements[name.substr(0, name.find_first_of("(/"))];
    }
    InputModel inputs(mapping_, prepared_, injective_);
    // A repaired input of this mode (repair): its redrawn elements replace the mode's draws.
    const auto repaired = state_.repairs.find(mode.name());
    const bool patched = repaired != state_.repairs.end() && repaired->second.has_value();
    if (patched) inputs.overrides = *repaired->second;
    ReadLog reads;
    V lv, rv;
    uint64_t premise_checks = 0;
    const auto element_started = std::chrono::steady_clock::now();
    try {
      for (Id root : {reference_value, kernel_value}) {
        ArenaEval eval(arena_, inputs, mode, limits(targeted), reads);
        eval.premise(&reference_.range_premise_lower, &reference_.range_premise_upper);
        eval.premise(&kernel_.range_premise_lower, &kernel_.range_premise_upper);
        for (const auto &[var, axis] : vars) {
          if (axis >= element.size()) throw Decline("output_axis");
          eval.bind(var, element[axis]);
        }
        ++state_.evaluations;
        const V v = eval.eval(root);
        premise_checks += eval.premise_checks();
        state_.steps += eval.steps();
        state_.peak_memo = std::max(state_.peak_memo, eval.peak_memo());
        (root == reference_value ? lv : rv) = v;
        if (!v.defined()) throw Decline(root == reference_value ? "reference_undefined" : "kernel_undefined");
        if (reference_value == kernel_value) { rv = lv; break; }
      }
    } catch (const Decline &d) {
      ++state_.declines[d.reason];
      if (d.reason == "time_budget")
        state_.element_seconds = std::max(2 * state_.element_seconds,
            2 * std::chrono::duration<double>(std::chrono::steady_clock::now() - element_started).count());
      return std::nullopt;
    }
    state_.element_seconds = std::max(state_.element_seconds,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - element_started).count());
    ++state_.compared;
    if (!certified_different(lv, rv)) return std::nullopt;
    // Validity of this input beyond construction: caller predicate assumptions, the floating range premise.
    J rejected;
    try {
      if (prepared_)
        for (Id p : prepared_->predicates) {
          // A branch premise is a decided branch condition: checked below with the scope check.
          if (prepared_->branch_premises.contains(p)) continue;
          ArenaEval eval(arena_, inputs, mode, limits(true), reads);
          if (truth(eval.eval(p)) != 1) throw Decline("predicate_assumption_not_satisfied");
        }
      (void)premise_used;  // the range premise is checked during the evaluation (ArenaEval::check_premise)
    } catch (const Decline &d) {
      ++state_.declines["candidate_" + d.reason];
      if (state_.candidates_rejected.size() < 8)
        state_.candidates_rejected.push_back({{"family", j}, {"mode", mode.name()}, {"reason", d.reason},
                                              {"reference", lv.json()}, {"kernel", rv.json()}});
      return std::nullopt;
    }
    bool scope_unchecked = !options_.scope_unchecked.empty();
    // The decided branch conditions at this input: a witness only when every one certainly takes its decided side.
    J scope_check;
    if (scope_unchecked && checks_conditions()) {
      scope_check = check_conditions(mode, inputs);
      const auto status = scope_check.value("status", "");
      if (status == "holds") scope_unchecked = false;
      else if (!patched && !state_.repairs.contains(mode.name()) && (status == "other_side" || status == "undecided")) {
        // Some decided condition fails at this input: redraw the elements the failing conditions read until every
        // condition holds (repair), then evaluate this element again on the repaired input, from the start.
        state_.repairs[mode.name()] = repair(mode, inputs);
        if (state_.repairs[mode.name()])
          return try_element(j, reference_family, kernel_family, reference_value, kernel_value, vars, element, mode, targeted, premise_used);
      }
    }
    if (!refine_until_ && !scope_unchecked)
      refine_until_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(int64_t(options_.refine_seconds * 1000));
    // Relative gap: the distance between the two enclosures over the larger magnitude (1 for an infinity or an
    // undefined side).
    double relative_gap = 1.0;
    if (lv.is_num() && rv.is_num()) {
      const Q distance = lv.hi < rv.lo ? rv.lo - lv.hi : lv.lo - rv.hi;
      const Q magnitude = std::max({lv.lo < 0 ? -lv.lo : lv.lo, lv.hi < 0 ? -lv.hi : lv.hi,
                                    rv.lo < 0 ? -rv.lo : rv.lo, rv.hi < 0 ? -rv.hi : rv.hi});
      bool ok1 = true, ok2 = true;
      const long double d = to_ld(distance, false, ok1), m = to_ld(magnitude, true, ok2);
      relative_gap = ok1 && ok2 && m > 0 ? double(d / m) : 0.0;
    }
    // The hardware label: both sides with floating semantics (skipped while the branch scope is unchecked).
    J floating = J::object();
    J unknown_causes = J::array();
    std::string label = "unknown";
    if (scope_unchecked) floating = {{"not_evaluated", "branch_scope_unchecked"}};
    else {
      int side = 0;
      std::optional<RawEval> raw;
      try {
        V reference_floating, kernel_floating;
        std::string output_type, types[2];
        for (side = 0; side < 2; ++side) {
          auto label_limits = limits(true);
          label_limits.steps = options_.label_steps;
          raw.emplace(raw_side(side ? kernel_ : reference_, side == 1), inputs, mode, RawEval::Mode::Floating, label_limits);
          ++state_.raw_evaluations;
          (side ? kernel_floating : reference_floating) = raw->family(side ? kernel_family : reference_family, element);
          types[side] = raw->output_type;
          if (!raw->first_unknown.empty()) unknown_causes.push_back(std::string(side ? "kernel: " : "reference: ") + raw->first_unknown);
        }
        // One side stores the encoding of the other side's floating format (e.g. bf16 bits computed with integer
        // operations): its exact bits read as that format; inexact bits, or another width, are unknown.
        for (int k = 0; k < 2; ++k) {
          V &v = k ? kernel_floating : reference_floating;
          const std::string &mine = types[k], &other = types[1 - k];
          const auto theirs = float_format(other);
          if (float_format(mine) || !theirs || mine.empty()) continue;
          const auto z = integer(v);
          if (integer_type(mine) && type_width(mine) == theirs->width && z) v = decode_view(modz(*z, pow2(theirs->width)), theirs->width, other);
          else v = V::undef();
          types[k] = other;
        }
        output_type = types[1];
        floating = {{"reference", reference_floating.json()}, {"kernel", kernel_floating.json()}, {"output_type", output_type}};
        if (!unknown_causes.empty()) floating["unknown_causes"] = unknown_causes;
        if (certified_different(reference_floating, kernel_floating)) {
          // Guard against a floating model error: an ideal gap below the output format's unit roundoff is never
          // confirmed (the label stays unknown).
          const auto f = float_format(output_type);
          if (f && lv.is_num() && rv.is_num() && relative_gap < std::ldexp(1.0, -int(f->precision))) {
            label = "unknown";
            floating["guard"] = "ideal_gap_below_output_precision";
          } else label = "yes";
        } else if (reference_floating.exact() && kernel_floating.exact() && reference_floating.lo == kernel_floating.lo) label = "no";
      } catch (const Decline &d) {
        floating = {{"declined", d.reason}, {"side", side ? "kernel" : "reference"}};
        if (raw) {
          floating["at"] = raw->decline_path();
          // The first node the floating evaluation could not enclose (an unknown value that led to the decline).
          if (!raw->first_unknown.empty()) floating["first_unknown"] = raw->first_unknown;
        }
      }
    }
    J listed = J::array();
    std::map<std::string, std::pair<uint64_t, std::pair<std::string, std::string>>> summary;
    // Inputs with fewer elements read are listed first, so a small index input is not hidden behind a large one.
    std::map<std::string, uint64_t> read_counts;
    for (const auto &[key, bits] : reads) ++read_counts[key.first];
    std::vector<const ReadLog::value_type *> ordered_reads;
    ordered_reads.reserve(reads.size());
    for (const auto &entry : reads) ordered_reads.push_back(&entry);
    std::stable_sort(ordered_reads.begin(), ordered_reads.end(), [&](const auto *x, const auto *y) {
      return read_counts[x->first.first] < read_counts[y->first.first];
    });
    for (const auto *entry : ordered_reads) {
      const auto &[key, bits] = *entry;
      const auto *in = inputs.input(key.first);
      const unsigned width = in ? in->element_bytes.convert_to<unsigned>() * 8 : 0;
      const std::string storage = in && !in->storage.empty() ? in->storage : "u" + std::to_string(width);
      const V value = decode_view(bits, width, storage);
      const std::string text = value.exact() ? str(value.lo) : std::string("bits");
      if (listed.size() < 1024) {
        J coords = J::array();
        for (const auto &c : key.second) coords.push_back(c.convert_to<std::string>());
        listed.push_back({{"input", key.first}, {"coordinates", coords}, {"type", storage},
                          {"bits", "0x" + bits.str(0, std::ios_base::hex)}, {"value", text}});
      }
      auto &s = summary[key.first];
      ++s.first;
      (void)s.second;
    }
    J per_input = J::object();
    for (const auto &[name, s] : summary) per_input[name] = s.first;
    J element_json = J::array(), original = J::array();
    for (const auto &c : element) element_json.push_back(c.convert_to<std::string>());
    try {
      if (reference_family.contains("coordinate_bindings")) {
        RawEval raw(raw_side(reference_, false), inputs, mode, RawEval::Mode::Ideal, limits(true));
        for (size_t k = 0; k < reference_family.at("coordinate_bindings").size(); ++k) {
          J one = reference_family;
          one.erase("coordinate_bindings");
          one["body"] = reference_family.at("coordinate_bindings")[k];
          auto z = integer(raw.family(one, element));
          original.push_back(z ? J(z->convert_to<std::string>()) : J(nullptr));
        }
      }
    } catch (const Decline &) {}
    J report{{"status", scope_unchecked ? "scope_unchecked" : label == "yes" ? "certified" : "certified_ideal_real"},
             {"relative_gap", relative_gap},
             {"family", j},
             {"output_element", {{"piece", reference_family.value("allocation", std::string())}, {"piece_coordinates", element_json},
                                 {"reference_output_coordinates", original}}},
             {"mode", mode.name()},
             {"generator", "element bits = InputModel::bits(mode seed, input name, row-major element index); "
                           "floats finite in their storage type, integers in their declared range, fixed inputs as declared"},
             {"inputs", listed}, {"inputs_read", reads.size()}, {"inputs_read_per_input", per_input},
             {"inputs_listed_limit", 1024},
             {"reference", lv.json()}, {"kernel", rv.json()},
             {"semantics", "ideal_real values of the comparison's own imported expressions (Arena), outward-rounded "
                           "rational intervals; exact output equality"},
             {"differs_in_floating", label},
             {"ideal_real_only", label == "no" ? J(true) : label == "yes" ? J(false) : J(nullptr)}, {"floating", floating},
             {"families_involved", J::array({j})},
             {"probe_phase", targeted ? "targeted_after_decline" : "early_before_proof"},
             {"range_premise_checked", premise_checks > 0}, {"range_premise_checks", premise_checks}};
    if (!options_.scope.empty()) report["scope"] = options_.scope;
    if (scope_unchecked) report["scope_unchecked"] = options_.scope_unchecked;
    if (!scope_check.is_null()) report["scope_check"] = scope_check;
    if (patched) {
      // The repaired elements: the mode's draws with these elements replaced (each redrawn by the same generator).
      J repaired_inputs = J::array();
      for (const auto &[key, bits] : inputs.overrides) {
        if (repaired_inputs.size() >= 256) break;
        const auto *in = inputs.input(key.first);
        const unsigned width = in ? in->element_bytes.convert_to<unsigned>() * 8 : 0;
        const std::string storage = in && !in->storage.empty() ? in->storage : "u" + std::to_string(width);
        const V value = decode_view(bits, width, storage);
        J coords = J::array();
        for (const auto &c : key.second) coords.push_back(c.convert_to<std::string>());
        repaired_inputs.push_back({{"input", key.first}, {"coordinates", coords}, {"type", storage},
                                   {"bits", "0x" + bits.str(0, std::ios_base::hex)},
                                   {"value", value.exact() ? str(value.lo) : std::string("bits")}});
      }
      report["repaired_inputs"] = repaired_inputs;
      report["repaired_input_count"] = inputs.overrides.size();
      report["generator"] = report["generator"].get<std::string>() + "; then the repaired_inputs elements replaced "
                            "(redrawn so that every decided branch condition holds)";
    }
    // Every certified ideal-real difference whose input satisfies every declaration and
    // whose branch-decision scope holds is a finding; the floating label stays in the record (yes / no / unknown)
    // and only names the reason: certified_counterexample (label yes), certified_safeguard_constant (the safeguard
    // certificate holds), certified_ideal_real (otherwise). A scope-unchecked difference is no witness.
    report["confirmed"] = !scope_unchecked;
    if (!scope_unchecked && label != "yes") {
      J certificate = safeguard_certificate(j, kernel_family, reference_value, kernel_value, vars, element, mode, inputs, lv, rv, premise_checks, targeted);
      if (state_.safeguard_checks.size() < 8) state_.safeguard_checks.push_back(certificate);
      if (certificate.value("status", "") == "certified") {
        report["safeguard_certificate"] = certificate;
        report["status"] = "certified_safeguard_constant";
        report["confirmed"] = true;
      }
    }
    return report;
  }
};

}  // namespace rg::cex
