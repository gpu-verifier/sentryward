#pragma once

#include <array>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "sentryward/scalar_fold/graph.h"
#include "sentryward/scalar_fold/output_family.h"

namespace sentryward::scalar_fold {

struct Output {
  std::string allocation;
  std::uint64_t offset = 0, bytes = 0;
  Ref value;
};

// The decided branch conditions of an input with branch_decisions: every
// dynamic visit of a decided conditional branch in the launch, as the ideal-real value of the branch's
// predicate register in a graph of its own. `required` is the predicate value under which the visit takes
// the decided side. In class mode the members' visits are their representative's instantiated for the
// member (as outputs are lifted). `unavailable` is nonempty (the reason) when some visit has no condition:
// the set is then incomplete and nothing may rely on it. Never compared; read only by the
// counterexample probe, to check that a witness input takes every decided side.
struct BranchCondition {
  std::uint64_t line = 0, thread = 0, visit = 0, decision = 0;
  std::array<std::uint64_t, 3> cta{};
  bool required = false, member = false;
  Ref value;
};
struct BranchConditions {
  Graph graph;
  std::vector<BranchCondition> entries;
  std::string unavailable;
  // Visits whose condition and decided value equal an earlier entry's (one entry checks them all).
  std::uint64_t observations = 0, representative_instances = 0, member_instances = 0, duplicate_visits = 0;
};

struct Artifact {
  Graph graph;
  std::vector<Output> outputs;
  std::vector<OutputFamily> output_families;
  // Decided branch conditions (null: the input has no branch decisions or they were not requested).
  std::shared_ptr<const BranchConditions> branch_conditions;
};

}  // namespace sentryward::scalar_fold
