#pragma once
#include "equivalence_context.hpp"
#include "input.hpp"
#include "sentryward/reference_guided/comparison.h"

namespace rg {
// Owned documents move into importers. No file I/O, stdout or process control.
ComparisonResult compare(Document reference, Document kernel, J mapping,
    const ComparisonOptions& options={}, EquivalenceContext context={},
    InputContract contract={}, const ContextBuilder& build_context={});
}
