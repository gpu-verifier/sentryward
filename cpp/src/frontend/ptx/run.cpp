#include "run_pipeline.hpp"

#include <exception>
#include <pthread.h>

namespace {
// The attempts of one call: a class-mode attempt that may restart in another mode (ModeRestart:
// table atoms, founder planning, then unit order), then one that restarts per unit
// (PerUnitRestart), which receives the call's inputs, its start time and its verdict.
int RunAttempts(int argc, char **argv) {
  CallInputs inputs;
  AttemptHistory history;
  for (;;) {
    try {
      return RunAttempt(argc, argv, inputs, history);
    } catch (const ModeRestart &restart) {
      history.started = restart.started;
      (restart.kind == ModeRestart::Kind::TableAtoms     ? history.table_atoms
       : restart.kind == ModeRestart::Kind::FounderOrder ? history.founder_order
                                                         : history.founder_plan) = true;
      // The attempt's pages, freed by its unwinding, go back before the next attempt.
      sentryward::TrimHeap();
    } catch (PerUnitRestart &restart) {
      history.started = restart.started;
      history.unit = std::move(restart);
      sentryward::TrimHeap();
    }
  }
}
struct AnalysisCall {
  int argc;
  char **argv;
  int result = 1;
  std::exception_ptr error;
};
void *AnalysisThread(void *data) {
  auto &call = *static_cast<AnalysisCall *>(data);
  try {
    call.result = RunAttempts(call.argc, call.argv);
  } catch (...) {
    call.error = std::current_exception();
  }
  return nullptr;
}
} // namespace

// The analysis runs on one thread whose call stack is work_bounds::kAnalysisStackFactor times the
// 8 MiB main-thread stack (reserved address space; only the pages a recursion touches become
// resident), and the depth guards of its recursions are scaled by the same factor
// (work_bounds::SetStackFactor): a recursion stops at the stack, as a memory limit, not at a fixed
// depth chosen for 8 MiB. In process: the main thread only waits for it. Without that thread (the
// address space refused), the analysis runs here with the fixed guards.
int main(int argc, char **argv) {
  AnalysisCall call{argc, argv};
  pthread_attr_t attributes;
  pthread_t thread;
  const std::size_t bytes = sentryward::work_bounds::kMainStackBytes * sentryward::work_bounds::kAnalysisStackFactor;
  if (pthread_attr_init(&attributes) == 0) {
    const bool sized = pthread_attr_setstacksize(&attributes, bytes) == 0;
    if (sized) sentryward::work_bounds::SetStackFactor(sentryward::work_bounds::kAnalysisStackFactor);
    const bool started = sized && pthread_create(&thread, &attributes, AnalysisThread, &call) == 0;
    pthread_attr_destroy(&attributes);
    if (started) {
      pthread_join(thread, nullptr);
      if (call.error) std::rethrow_exception(call.error);
      return call.result;
    }
  }
  sentryward::work_bounds::SetStackFactor(1);
  return RunAttempts(argc, argv);
}
