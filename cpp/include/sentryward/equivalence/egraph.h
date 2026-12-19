#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <span>
#include <memory>
#include <optional>
#include <vector>

#include "sentryward/scalar_fold/graph.h"

namespace sentryward::equivalence {

enum class Status { Equivalent, NotProven, Unsupported };

struct Options {
  std::size_t max_nodes = 1000000;
  std::size_t max_iterations = 32;
  std::chrono::milliseconds timeout{1200000};
  std::uint32_t outer_binders = 0;
  // Validated domains for this comparison only. Empty means unbounded/unknown;
  // Fold binder extents are never inferred from a global index number.
  std::vector<std::uint64_t> outer_index_extents;
  // Zero adds no cap beyond the comparison budget. Small update
  // compilations additionally cap all Engine work, not just enode count.
  std::size_t max_work = 0;
};

// Precompile a bounded, parameterized local expression. Parameters are opaque:
// callers bind them directly and validate domain/allocation/binder relations
// separately. Root queries do no e-matching, import, union, rebuild or saturation.
struct Result;
class FrozenUpdateEgraph {
 public:
  struct Lookup { std::optional<std::size_t> eclass; std::size_t work=0; };
  FrozenUpdateEgraph(const scalar_fold::Graph&, std::span<const scalar_fold::Ref>,
                    Options, std::span<const std::string> positive_parameters = {});
  ~FrozenUpdateEgraph();
  FrozenUpdateEgraph(FrozenUpdateEgraph&&) noexcept;
  FrozenUpdateEgraph& operator=(FrozenUpdateEgraph&&) noexcept;
  // O(1) access to an already imported, normalized root. No new proof work.
  Lookup importedRoot(std::size_t index) const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct Statistics {
  std::size_t nodes = 0;
  std::size_t iterations = 0;
  std::size_t rewrite_unions = 0;
  std::size_t congruence_unions = 0;
  // Monotone e-class summaries; counters cover transfer evaluations, not
  // saturation complexity. No logical Fold elements are enumerated here.
  std::size_t property_evaluations = 0;
  std::size_t property_updates = 0;
};

struct Result {
  Status status = Status::NotProven;
  std::string reason;
  Statistics statistics;
};

}  // namespace sentryward::equivalence
