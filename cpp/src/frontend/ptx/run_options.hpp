#pragma once
#include "run_support.hpp"
#include "sentryward/algorithm/base/work_bounds.h"

namespace {
// The run's options. Each option is described once, in kOptions below (name, value, help text,
// visibility, parser, range check, records); the fields here hold the parsed values.
struct Options {
  std::string ptx, config, report;
  std::string equivalence_mapping;
  std::string reference_provenance;
  bool reference_stdin = false;
  double equivalence_timeout = 100;
  std::optional<std::pair<std::uint64_t, std::uint64_t>> value_thread_range;
  bool compress_thread_records = true;
  bool analyze_values = false;
  bool trusted_reference = false;
  bool analyze_scalar_fold = false;
  bool exhaustive_memory_search = false;
  bool continue_memory_search = false;
  double timeout = 0, sync_timeout = 600;
  std::optional<std::uint64_t> rss_mib;
  // --default-budget-jobs: the number of verifiers that run at once and share the default memory
  // budget (no --rss-limit-mib); each enforces that share only (EnforcedMemoryMib).
  std::optional<std::uint64_t> default_budget_jobs;
  std::size_t threads = 8;
  bool require_equivalence = false;
  std::string reference_failure_json;
  // PTX instructions one lane may execute. A terminal bound (work_bounds.h): 2^40 by default, so a
  // run ends at its time limit, not at a step count. The option sets it, for unit tests of the
  // step-limit report.
  std::uint64_t max_steps_per_thread = std::uint64_t(1) << 40;
  // Analysis work thresholds (work_bounds.h): the scalar graph's node threshold (ScalarFoldOptions::
  // max_nodes) and the per-unit re-run's value instance threshold (run_lifting.hpp). Neither stops
  // the analysis: they only pace collections and choose representations (member families or copies,
  // table atoms, class-invariant coordinates). The options set them for unit tests and diagnosis.
  std::size_t scalar_fold_max_nodes = sentryward::value_analysis::ScalarFoldOptions{}.max_nodes;
  // The scalar fold's projection-cache retention size in graph nodes
  // (ScalarFoldOptions::retained_projection_nodes); unset: derived from the enforced memory limit
  // (ProjectionRetentionNodes, run_scalar_analysis.hpp); 0: the pressure point only. Decides which
  // cached projections a collection keeps, nothing else. Set for unit tests and diagnosis.
  std::optional<std::size_t> scalar_fold_retained_nodes;
  // Diagnosis: class mode copies each class while the copies fit the node budget
  // (ScalarFoldOptions::copies_first) instead of lifting member families first.
  bool scalar_fold_copies_first = false;
  std::uint64_t per_unit_restart_value_instances = std::uint64_t(1) << 26;
  // The symbolic address model's first SMT budget per pair (SymbolicSolverOptions::rlimit, z3
  // resource units; an unknown at it is asked again with the budget doubled) and the equivalence
  // check's round-1 affine state budget (AffineStateLimits::states).
  unsigned smt_rlimit = alg::SymbolicSolverOptions{}.rlimit;
  std::uint64_t affine_state_max_states = 131072;
  // The equivalence check's round-1 case-analysis variables (rg::ComparisonOptions::case_variable_limit;
  // later rounds scale it). Its other route bounds keep rg::ComparisonOptions' defaults.
  std::uint64_t eq_case_variables = 6;
  // The equivalence comparison's segment size in MiB of estimated state (rg::ComparisonOptions::
  // segment_bytes): a memory bound for comparisons with many output families; 0 disables. A
  // comparison that stays below it is unchanged.
  std::size_t equivalence_segment_mib = 40960;
  // Disk spill (spill_store.h): the directory in which a run's spill directory is made (default: the
  // report's directory, else the working directory), the byte quota in MiB (default: the smaller of
  // 400 GiB and the volume's free space minus 50 GiB; 0 allows no spill), and the least size of an
  // idle comparison input that is spilled (smaller ones stay in memory).
  std::string spill_dir;
  std::optional<std::uint64_t> spill_limit_mib;
  std::uint64_t spill_min_mib = 256;
  // The least in-memory size of the scalar-fold artifact's conversion (its comparison document) that
  // is converted through the spill store when the artifact has no later reader.
  std::uint64_t spill_conversion_mib = 8192;
  // --eq-single-round (diagnosis, unit tests): the comparison's round 1 only
  // (rg::ComparisonOptions::escalate_route_bounds false); recorded in internal.analysis_budgets.
  bool eq_single_round = false;
  // --no-counterexample-probe (diagnosis, unit tests of proof routes on deliberately wrong kernels): the comparison
  // runs without its counterexample probe (rg::ComparisonOptions::counterexample_probe false); recorded in
  // internal.analysis_budgets.
  bool no_counterexample_probe = false;
  alg::PtxAssumptions assumptions;
  // Cross-CTA class mode and value lifting are decided automatically (PlanUnits).
};
std::uint64_t Count(const std::string &text) {
  std::uint64_t n{};
  auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), n);
  if (error != std::errc{} || end != text.data() + text.size())
    throw std::invalid_argument("expected nonnegative integer: " + text);
  return n;
}
double Seconds(const std::string &text) {
  std::size_t end{};
  double n = std::stod(text, &end);
  if (end != text.size() || !std::isfinite(n))
    throw std::invalid_argument("expected finite timeout: " + text);
  return n;
}
// Bytes per MiB.
constexpr std::uint64_t kMiB = std::uint64_t(1) << 20;
// How often the monitor samples memory and elapsed time (Monitor::Watch).
constexpr auto kMonitorInterval = std::chrono::milliseconds(100);
// The default memory budget's share of the memory the process may use (UsableMemory,
// EnforcedMemoryMib), as numerator / denominator. The rest is headroom for what the budget does
// not see in time (the monitor samples every kMonitorInterval) and for the operating system, so
// that a run reaching the budget is stopped by the monitor rather than by the operating system.
constexpr std::uint64_t kDefaultBudgetNumerator = 9, kDefaultBudgetDenominator = 10;
static_assert(kDefaultBudgetNumerator * 100 / kDefaultBudgetDenominator == 90, "--rss-limit-mib's help states 90%");

// One command-line option. The parser, --help and the budget record are generated from kOptions.
struct OptionSpec {
  std::string_view name;
  // The value's placeholder in --help ("FILE", "N"); empty: a flag without a value.
  std::string_view value;
  // The --help text; '\n' continues it on the next line.
  std::string_view help;
  // Accepted but not listed by --help: unit-test and diagnosis options (docs/developer-options.md).
  bool hidden = false;
  // Sets the option's fields from its value (empty for a flag); throws std::invalid_argument for a
  // value it cannot parse.
  void (*parse)(Options &, const std::string &) = nullptr;
  // The parsed value's range, checked once every option is parsed: false refuses the run with
  // "invalid timeout/RSS/thread option". Null: every parsed value is in range.
  bool (*valid)(const Options &) = nullptr;
  // A budget (`budget`) is recorded in the report's internal.analysis_budgets under `key` when its
  // value (`recorded`) differs from its default, recorded(Options{}) (NonDefaultBudgets).
  const char *key = nullptr;
  Json (*recorded)(const Options &) = nullptr;
  bool budget = false;
  // --help's statement of the default; empty: recorded(Options{}) when that is a number.
  std::string_view default_text = {};
};

// Every option, in --help order (the hidden ones last).
const OptionSpec kOptions[] = {
    {.name = "--ptx", .value = "FILE", .help = "The PTX module (required)",
     .parse = [](Options &o, const std::string &v) { o.ptx = v; }},
    {.name = "--config", .value = "FILE", .help = "The kernel input (input.json; required)",
     .parse = [](Options &o, const std::string &v) { o.config = v; }},
    {.name = "--report", .value = "FILE", .help = "Also write the report to FILE",
     .parse = [](Options &o, const std::string &v) { o.report = v; }},
    {.name = "--wellsync-timeout-seconds", .value = "SECONDS", .help = "Time budget of the synchronization check",
     .parse = [](Options &o, const std::string &v) { o.sync_timeout = Seconds(v); },
     .valid = [](const Options &o) { return o.sync_timeout > 0; },
     .recorded = [](const Options &o) { return Json(o.sync_timeout); }},
    {.name = "--timeout-seconds", .value = "SECONDS", .help = "Time budget of the whole run",
     .parse = [](Options &o, const std::string &v) { o.timeout = Seconds(v); },
     .valid = [](const Options &o) { return o.timeout >= 0; },
     .default_text = "none"},
    {.name = "--rss-limit-mib", .value = "MIB", .help = "Positive memory budget of the run (RSS or physical footprint)",
     .parse = [](Options &o, const std::string &v) { o.rss_mib = Count(v); },
     .valid = [](const Options &o) { return !o.rss_mib || (*o.rss_mib != 0 && *o.rss_mib <= UINT64_MAX / kMiB); },
     .default_text = "90% of the memory the process may\nuse: physical memory, bounded by its cgroup limit"},
    {.name = "--default-budget-jobs", .value = "N",
     .help = "Without --rss-limit-mib: N verifiers run at once and share the\ndefault budget; each enforces 1/N of it",
     .parse = [](Options &o, const std::string &v) { o.default_budget_jobs = Count(v); },
     .default_text = "1"},
    {.name = "--sync-threads", .value = "N",
     .help = "Worker threads of the synchronization check, class mode's look-ahead\nand the lowering (1 to 64)",
     .parse = [](Options &o, const std::string &v) { o.threads = Count(v); },
     .valid = [](const Options &o) { return o.threads >= 1 && o.threads <= 64; },
     .recorded = [](const Options &o) { return Json(o.threads); }},
    {.name = "--exhaustive-memory-search", .help = "Enumerate/count all race pairs",
     .parse = [](Options &o, const std::string &) { o.exhaustive_memory_search = true; }},
    {.name = "--continue-memory-search", .help = "Scan all optimized ordering constraints; retain one witness",
     .parse = [](Options &o, const std::string &) { o.continue_memory_search = true; }},
    {.name = "--analyze-values", .help = "Verify both semantic views and eliminate constant-address memory",
     .parse = [](Options &o, const std::string &) { o.analyze_values = true; }},
    {.name = "--analyze-scalar-fold", .help = "Lower checked output expressions to scalar + Fold\n(implies --analyze-values)",
     .parse = [](Options &o, const std::string &) { o.analyze_scalar_fold = o.analyze_values = true; }},
    {.name = "--trusted-reference", .help = "Trust correctness; preserve synchronous memory order without verification",
     .parse = [](Options &o, const std::string &) { o.trusted_reference = o.analyze_values = true; }},
    {.name = "--value-thread-range", .value = "FIRST:COUNT",
     .help = "Extract a thread subset; requires cross-subset validation",
     .parse = [](Options &o, const std::string &text) {
       const auto colon = text.find(':');
       if (colon == std::string::npos) throw std::invalid_argument("expected FIRST:COUNT");
       const auto first = Count(text.substr(0, colon)), count = Count(text.substr(colon + 1));
       if (!count || first > UINT32_MAX || count > UINT32_MAX - first)
         throw std::invalid_argument("invalid thread range");
       o.value_thread_range = {{first, first + count}};
     }},
    {.name = "--no-thread-record-compression", .help = "Disable template execution and shared records for comparison",
     .parse = [](Options &o, const std::string &) { o.compress_thread_records = false; }},
    {.name = "--assume", .value = "KEY", .help = "Enable a semantic assumption (config/assumption-pool.json)",
     .parse = [](Options &o, const std::string &name) {
       if (!alg::DefaultPtxAssumptions().contains(name))
         throw std::invalid_argument("unknown semantic assumption " + name);
       o.assumptions[name] = true;
     }},
    {.name = "--no-assume", .value = "KEY", .help = "Disable a semantic assumption",
     .parse = [](Options &o, const std::string &name) {
       if (!alg::DefaultPtxAssumptions().contains(name))
         throw std::invalid_argument("unknown semantic assumption " + name);
       o.assumptions[name] = false;
     }},
    {.name = "--reference-stdin",
     .help = "Read the reference expression from stdin and check equivalence\n(implies --analyze-scalar-fold)",
     .parse = [](Options &o, const std::string &) { o.reference_stdin = o.analyze_values = o.analyze_scalar_fold = true; }},
    {.name = "--equivalence-mapping", .value = "FILE", .help = "The reference binding of the equivalence check",
     .parse = [](Options &o, const std::string &v) { o.equivalence_mapping = v; }},
    {.name = "--reference-provenance", .value = "FILE", .help = "The reference's provenance (fixed-input metadata)",
     .parse = [](Options &o, const std::string &v) { o.reference_provenance = v; }},
    {.name = "--equivalence-timeout-seconds", .value = "SECONDS", .help = "Time budget of the equivalence comparison",
     .parse = [](Options &o, const std::string &v) { o.equivalence_timeout = Seconds(v); },
     .valid = [](const Options &o) { return o.equivalence_timeout > 0; },
     .recorded = [](const Options &o) { return Json(o.equivalence_timeout); }},
    {.name = "--require-equivalence",
     .help = "Report a missing reference as the equivalence check's result\n(implies --analyze-scalar-fold)",
     .parse = [](Options &o, const std::string &) { o.require_equivalence = o.analyze_values = o.analyze_scalar_fold = true; }},
    {.name = "--reference-failure-json", .value = "JSON",
     .help = "The reference capture's failure report, the equivalence check's\nresult (implies --require-equivalence)",
     .parse = [](Options &o, const std::string &v) { o.reference_failure_json = v; }},
    {.name = "--max-steps-per-thread", .value = "N",
     .help = "PTX instructions one thread may execute; threads that run one shared path\ntogether get 100*N steps as a group",
     .hidden = true, .parse = [](Options &o, const std::string &v) { o.max_steps_per_thread = Count(v); },
     .valid = [](const Options &o) { return o.max_steps_per_thread != 0; },
     .key = "max_steps_per_thread", .recorded = [](const Options &o) { return Json(o.max_steps_per_thread); },
     .budget = true},
    {.name = "--scalar-fold-max-nodes", .value = "N",
     .help = "Scalar graph node threshold: paces collections, picks representations", .hidden = true,
     .parse = [](Options &o, const std::string &v) { o.scalar_fold_max_nodes = Count(v); },
     .valid = [](const Options &o) { return o.scalar_fold_max_nodes != 0; },
     .key = "scalar_fold_max_nodes", .recorded = [](const Options &o) { return Json(o.scalar_fold_max_nodes); },
     .budget = true},
    {.name = "--scalar-fold-retained-nodes", .value = "N",
     .help = "Scalar graph size up to which collections keep cached projections\n(0: three quarters of the node threshold)",
     .hidden = true, .parse = [](Options &o, const std::string &v) { o.scalar_fold_retained_nodes = Count(v); },
     .key = "scalar_fold_retained_nodes", .recorded = [](const Options &o) {
       return o.scalar_fold_retained_nodes ? Json(*o.scalar_fold_retained_nodes) : Json(nullptr);
     },
     .budget = true, .default_text = "the memory limit / 4 KiB"},
    {.name = "--scalar-fold-copies-first", .help = "Class mode copies classes before lifting member families",
     .hidden = true, .parse = [](Options &o, const std::string &) { o.scalar_fold_copies_first = true; },
     .key = "scalar_fold_copies_first", .recorded = [](const Options &o) { return Json(o.scalar_fold_copies_first); },
     .budget = true},
    {.name = "--per-unit-restart-value-instances", .value = "N",
     .help = "Per-unit re-run value threshold: picks representations", .hidden = true,
     .parse = [](Options &o, const std::string &v) { o.per_unit_restart_value_instances = Count(v); },
     .valid = [](const Options &o) { return o.per_unit_restart_value_instances != 0; },
     .key = "per_unit_restart_value_instances",
     .recorded = [](const Options &o) { return Json(o.per_unit_restart_value_instances); },
     .budget = true},
    {.name = "--smt-rlimit", .value = "N",
     .help = "First SMT resource units per address pair; an unknown is retried doubled", .hidden = true,
     .parse = [](Options &o, const std::string &v) {
       const auto n = Count(v);
       if (n > std::numeric_limits<unsigned>::max()) throw std::invalid_argument("--smt-rlimit is above 2^32-1");
       o.smt_rlimit = static_cast<unsigned>(n);
     },
     .valid = [](const Options &o) { return o.smt_rlimit != 0; },
     .key = "smt_rlimit", .recorded = [](const Options &o) { return Json(o.smt_rlimit); },
     .budget = true},
    {.name = "--affine-state-max-states", .value = "N", .help = "Equivalence affine state budget of round 1",
     .hidden = true, .parse = [](Options &o, const std::string &v) { o.affine_state_max_states = Count(v); },
     .valid = [](const Options &o) { return o.affine_state_max_states != 0; },
     .key = "affine_state_max_states", .recorded = [](const Options &o) { return Json(o.affine_state_max_states); },
     .budget = true},
    {.name = "--eq-case-variables", .value = "N",
     .help = "Case-analysis variables of round 1 (1 to 24; at most 2^(N+1) cases)", .hidden = true,
     .parse = [](Options &o, const std::string &v) { o.eq_case_variables = Count(v); },
     .valid = [](const Options &o) { return o.eq_case_variables != 0 && o.eq_case_variables <= 24; },
     .key = "eq_case_variables", .recorded = [](const Options &o) { return Json(o.eq_case_variables); },
     .budget = true},
    {.name = "--eq-single-round",
     .help = "Equivalence round 1 only (a not-proven may then depend on a route bound)", .hidden = true,
     .parse = [](Options &o, const std::string &) { o.eq_single_round = true; },
     .key = "eq_single_round", .recorded = [](const Options &o) { return Json(o.eq_single_round); },
     .budget = true},
    {.name = "--equivalence-segment-mib", .value = "N",
     .help = "Equivalence comparison segment size, estimated MiB (0: one segment)", .hidden = true,
     .parse = [](Options &o, const std::string &v) { o.equivalence_segment_mib = Count(v); }},
    {.name = "--no-counterexample-probe", .help = "The equivalence comparison runs without its counterexample probe",
     .hidden = true, .parse = [](Options &o, const std::string &) { o.no_counterexample_probe = true; },
     .key = "no_counterexample_probe", .recorded = [](const Options &o) { return Json(o.no_counterexample_probe); },
     .budget = true},
    {.name = "--spill-dir", .value = "DIR", .help = "Where the run's spill directory is made", .hidden = true,
     .parse = [](Options &o, const std::string &v) { o.spill_dir = v; },
     .default_text = "the report's directory, else the working directory"},
    {.name = "--spill-limit-mib", .value = "MIB", .help = "Spill quota (0: no spill)", .hidden = true,
     .parse = [](Options &o, const std::string &v) { o.spill_limit_mib = Count(v); },
     .default_text = "the smaller of 400 GiB and the free space minus 50 GiB"},
    {.name = "--spill-min-mib", .value = "MIB", .help = "Least size of an idle comparison input that is spilled",
     .hidden = true, .parse = [](Options &o, const std::string &v) { o.spill_min_mib = Count(v); }},
    {.name = "--spill-conversion-mib", .value = "MIB",
     .help = "Least size of a kernel expression's comparison document that is converted\nthrough the spill store",
     .hidden = true, .parse = [](Options &o, const std::string &v) { o.spill_conversion_mib = Count(v); }},
};

const OptionSpec *FindOption(std::string_view name) {
  for (const auto &spec : kOptions)
    if (spec.name == name) return &spec;
  return nullptr;
}
// The analysis work budgets (OptionSpec::budget) a run sets away from their defaults, recorded in
// the report; null when every budget is the default, so that default reports are unchanged.
Json NonDefaultBudgets(const Options &o) {
  const Options defaults;
  Json budgets = Json::object();
  for (const auto &spec : kOptions)
    if (spec.budget)
      if (auto value = spec.recorded(o); value != spec.recorded(defaults)) budgets[spec.key] = std::move(value);
  return budgets.empty() ? Json(nullptr) : budgets;
}
// A default as --help states it: an integral number without its fraction.
std::string DefaultText(const Json &value) {
  if (value.is_number_float() && std::floor(value.get<double>()) == value.get<double>())
    return std::to_string(static_cast<long long>(value.get<double>()));
  return value.dump();
}
// --help: the options that are not hidden, each with its default.
std::string HelpText() {
  constexpr std::size_t kColumn = 34;
  const Options defaults;
  std::string text = "sentryward-ptx --ptx FILE --config FILE [--report FILE] [options]\n";
  const auto line = [&](std::string head, std::string_view help) {
    head = "  " + head;
    head.append(head.size() + 2 <= kColumn ? kColumn - head.size() : 2, ' ');
    for (std::size_t start = 0;;) {
      const auto end = help.find('\n', start);
      text += head;
      text += help.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start);
      text += '\n';
      if (end == std::string_view::npos) break;
      start = end + 1;
      head.assign(kColumn, ' ');
    }
  };
  for (const auto &spec : kOptions) {
    if (spec.hidden) continue;
    std::string help(spec.help), default_value(spec.default_text);
    if (default_value.empty() && !spec.value.empty() && spec.recorded)
      if (const auto value = spec.recorded(defaults); value.is_number()) default_value = DefaultText(value);
    if (!default_value.empty()) help += " (default " + default_value + ")";
    line(std::string(spec.name) + (spec.value.empty() ? "" : " " + std::string(spec.value)), help);
  }
  line("--help", "Print this help and exit");
  return text;
}
Options Arguments(int argc, char **argv) {
  Options o;
  for (int k = 1; k < argc; ++k) {
    const std::string a = argv[k];
    if (a == "--help") {
      std::cout << HelpText();
      std::exit(0);
    }
    const auto *spec = FindOption(a);
    if (!spec) throw std::invalid_argument("unknown option " + a);
    std::string value;
    if (!spec->value.empty()) {
      if (++k >= argc) throw std::invalid_argument("missing value after " + a);
      value = argv[k];
    }
    spec->parse(o, value);
  }
  // A reported reference failure is the outcome of a required equivalence check.
  if (!o.reference_failure_json.empty()) o.require_equivalence = o.analyze_values = o.analyze_scalar_fold = true;
  if (o.ptx.empty() || o.config.empty())
    throw std::invalid_argument("--ptx and --config are required");
  if (o.value_thread_range && !o.analyze_values)
    throw std::invalid_argument("--value-thread-range requires --analyze-values");
  if (o.trusted_reference && (o.exhaustive_memory_search || o.continue_memory_search))
    throw std::invalid_argument("--trusted-reference does not perform memory-race search");
  if (o.continue_memory_search && o.exhaustive_memory_search)
    throw std::invalid_argument(
        "--continue-memory-search requires verification and cannot be combined with exhaustive search");
  if (o.default_budget_jobs && *o.default_budget_jobs == 0)
    throw std::invalid_argument("--default-budget-jobs must be positive");
  if (o.default_budget_jobs && o.rss_mib)
    throw std::invalid_argument("--default-budget-jobs shares the default memory budget; it cannot be combined "
                                "with --rss-limit-mib");
  for (const auto &spec : kOptions)
    if (spec.valid && !spec.valid(o)) throw std::invalid_argument("invalid timeout/RSS/thread option");
  return o;
}
} // namespace
