#pragma once
// Memory release between pipeline stages. Everything here is exact: it frees
// state whose contents no later step reads, keeping the counts the report prints.
#include "run_support.hpp"
#include "sentryward/reference_guided/document_spill.h"

namespace {
// TrimHeap (sentryward/support/heap.h) as a profiled stage.
void ReturnFreedPages(const char *stage) {
#if defined(__GLIBC__)
  alg::ProfileCall(stage, [] { sentryward::TrimHeap(); });
#else
  (void)stage;
#endif
}

// The counts of the synchronization-side members of a semantic program, kept for the report after
// ReleaseSynchronizationSide.
struct ReleasedSynchronizationSide {
  std::uint64_t execution_cohorts = 0, synchronization_groups = 0, synthetic_synchronization_nodes = 0;
  std::uint64_t memory_bindings = 0, memory_binding_stored_rows = 0, memory_binding_templates = 0;
};

// Once the synchronization check has returned (AnalyzeSourceArtifact: the check, the serialization of
// the checked memory effects and the value passes inside its verified callback), the memory bindings,
// synchronization groups, synthetic synchronization nodes and execution cohorts of the semantic
// program have no reader: the scalar fold reads the value graph and the memory-elimination result,
// the comparison neither, and the report only their counts (returned here). The value graph, the
// diagnostics and the MMA layouts are kept. Then the freed pages are returned. O(released entries).
ReleasedSynchronizationSide ReleaseSynchronizationSide(ptx::SemanticProgram &program) {
  ReleasedSynchronizationSide counts{program.execution_cohorts.size(), program.synchronization_groups.size(),
                                     program.synthetic_synchronization_nodes.size(), program.memory_bindings.size(),
                                     program.memory_bindings.storedBindingCount(),
                                     program.memory_bindings.bindingTemplateCount()};
  alg::ProfileCall("value.release_synchronization_side", [&] {
    program.memory_bindings = ptx::SemanticMemoryBindings{};
    std::vector<ptx::SynchronizationGroup>().swap(program.synchronization_groups);
    std::vector<alg::InstId>().swap(program.synthetic_synchronization_nodes);
    std::vector<ptx::ExecutionCohort>().swap(program.execution_cohorts);
  });
  ReturnFreedPages("value.return_freed_pages_after_check");
  return counts;
}
// The run's spill settings: the per-run directory is made in --spill-dir, else in the report's
// directory, else in the working directory; the quota is --spill-limit-mib or the store's default;
// reaching it ends the run through the monitor (memory limit, origin spill_quota).
sentryward::spill::Settings SpillSettings(const Options &options, Monitor &monitor) {
  sentryward::spill::Settings settings;
  settings.parent = !options.spill_dir.empty() ? options.spill_dir
      : !options.report.empty() ? std::filesystem::absolute(options.report).parent_path().string() : std::string(".");
  if (options.spill_limit_mib) settings.quota_bytes = *options.spill_limit_mib * kMiB;
  settings.on_stop = [&monitor](const sentryward::spill::QuotaStop &stop) { monitor.SpillQuotaExceeded(stop); };
  return settings;
}
// The report's "spill" section (present only when the run spilled). O(1).
Json SpillReport(const sentryward::spill::Store &store) {
  const auto s = store.stats();
  return {{"directory", s.directory}, {"file", "unnamed (O_TMPFILE or unlinked at creation; the directory removed at once)"},
          {"quota_mib", InMiB(s.quota)}, {"written_mib", InMiB(s.written)},
          {"read_mib", InMiB(s.read)}, {"peak_spilled_mib", InMiB(s.peak_live)},
          {"spilled_at_end_mib", InMiB(s.live)}, {"writes", s.writes}, {"reads", s.reads}};
}
}  // namespace
