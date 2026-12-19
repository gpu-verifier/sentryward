#pragma once

#include "sentryward/support/result.h"
#include "sentryward/algorithm/event_ir/program.h"
#include "sentryward/algorithm/source_ir/diagnostic.h"
#include "sentryward/algorithm/source_ir/program.h"
#include "sentryward/algorithm/source_ir/validator.h"

namespace sentryward::algorithm {

// One lowering gives both relations of a program: its graph is the execution order, and the
// memory order is that graph less the execution-only edges (LoweredProgram::memoryOrderGraph).
// The lowering serves the synchronization checks: memory accesses become operation issue and
// completion events (async effects keep only their access counts), with the same event IDs and
// dependency edges.
class Lowerer final {
 public:
  [[nodiscard]] Result<LoweredProgram, Diagnostic> run(const ValidatedSource& source) const;
  // Validates the program first; an invalid program fails with its least diagnostic.
  [[nodiscard]] Result<LoweredProgram, Diagnostic> run(const SourceProgram& source) const;
};

}  // namespace sentryward::algorithm
