#pragma once

#include <compare>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "execution.h"
#include "unit_facts.h"

namespace sentryward::frontend::ptx {
struct TmemAllocationId {
  std::uint32_t warp{}, instruction_index{};
  std::uint64_t occurrence{};
  auto operator<=>(const TmemAllocationId &) const = default;
  [[nodiscard]] std::string ResourceName() const;
};
struct TmemPointer {
  TmemAllocationId allocation;
  std::uint32_t encoded_offset{};
  auto operator<=>(const TmemPointer &) const = default;
  [[nodiscard]] std::optional<TmemPointer>
  AddEncoded(const Integer &delta) const;
  [[nodiscard]] std::string ResourceName() const {
    return allocation.ResourceName();
  }
};
struct TmemAtomSite {
  std::uint32_t warp{}, instruction_index{};
  std::uint64_t occurrence{};
  std::uint32_t ptx_line{};
  std::string opcode;
  auto operator<=>(const TmemAtomSite &) const = default;
  [[nodiscard]] TmemAllocationId Key() const {
    return {warp, instruction_index, occurrence};
  }
};
struct TmemAllocation {
  TmemAllocationId identifier;
  TmemAtomSite site;
  Integer shared_slot;
  std::uint32_t columns{}, cta_group = 1;
};
struct TmemUse {
  TmemAtomSite site;
  TmemAllocationId allocation;
  std::uint32_t encoded_offset{};
  std::string operation;
  auto operator<=>(const TmemUse &) const = default;
};
struct TmemPublicationRead {
  TmemAtomSite site;
  TmemAllocationId allocation;
  auto operator<=>(const TmemPublicationRead &) const = default;
};
struct TmemLifetimeIssue {
  std::string code, message;
  TmemAtomSite site;
  // Decided statically over the function's instructions: `site` names a PTX line only, no
  // executed warp or occurrence.
  bool static_site = false;
  auto operator<=>(const TmemLifetimeIssue &) const = default;
};
struct TmemOrderObligation {
  std::string kind;
  TmemAllocationId allocation;
  TmemAtomSite source, target;
  std::string message;
  auto operator<=>(const TmemOrderObligation &) const = default;
};
using ResolvedTmemOperand = std::variant<std::monostate, Integer, TmemPointer>;
// (lane id, record with its values) per lane of one atom: the Expanded element,
// or (ExpansionSite::Tmem) a Full read the analysis holds.
using TmemLaneExecutions = std::vector<std::pair<std::uint32_t, RecordView>>;
struct TmemAnalysisOptions {
  std::map<TmemAllocationId, TmemAllocationId> publication_resolution;
  bool allow_ambiguous_publications = false, allow_cta_group2 = false;
  std::function<void()> poll;
};
// The facts, their program and its lane records must remain alive and
// unmoved while this index is queried. Snapshots retain only pointer registers
// referenced by each static tcgen instruction, instead of copying a whole
// register map per event. They are keyed by the position of the record they
// precede. Resolve looks one up for an Expanded view and, when `positioned`
// (ExpansionSite::Tmem, which reads lanes without expanding them), for a Full
// or Slice read of that position: the views lowering holds where an expanded
// lane gave it the Expanded element. Other kinds (a prototype, a copy) get
// none.
struct TmemProvenanceIndex {
  const FactSource *facts = nullptr;
  bool positioned = false;
  std::vector<TmemAllocation> allocations;
  std::set<TmemAllocationId> zero_based_allocations;
  using Snapshot = std::vector<std::pair<std::string_view, TmemPointer>>;
  std::unordered_map<RecordRef, Snapshot> register_state_before;
  // The registers of each static tcgen instruction whose exact 32-bit value comes from TMEM
  // pointer bits the plain execution does not hold (the address of a zero-based allocation, or
  // the lane bits of one whose start column is unknown), keyed like register_state_before.
  using DerivedSnapshot = std::vector<std::pair<std::string_view, std::uint32_t>>;
  std::unordered_map<RecordRef, DerivedSnapshot> derived_before;
  std::vector<TmemPublicationRead> publication_reads;
  std::vector<TmemLifetimeIssue> issues;
  [[nodiscard]] ResolvedTmemOperand Resolve(std::uint32_t warp,
                                            const RecordView &,
                                            std::string_view operand,
                                            std::uint32_t lane) const;
  [[nodiscard]] ResolvedTmemOperand Resolve(std::uint32_t warp,
                                            const RecordView &,
                                            std::size_t operand,
                                            std::uint32_t lane) const;
  [[nodiscard]] std::optional<TmemPointer>
  NormalizeTaddr(const ResolvedTmemOperand &) const;
  [[nodiscard]] const TmemAllocation *AllocationById(TmemAllocationId) const;
};
struct TmemLifetimeAnalysis {
  TmemProvenanceIndex provenance;
  std::vector<TmemUse> uses;
  std::vector<std::pair<TmemAtomSite, TmemAllocationId>> deallocations;
  std::vector<TmemLifetimeIssue> issues;
  std::vector<TmemOrderObligation> ordering_obligations;
  bool cluster_pairing_required = false;
  // Every two TMEM allocations of the CTA are live at the same time (each is allocated, in one
  // warp's program order, before the other's deallocation), all cta_group::1 and at most 512
  // columns in all: the allocator gave them disjoint columns, and no allocation reuses another's.
  // Lowering then names them without the CTA's shared TMEM alias scope
  // (UnitInterner::ExclusiveTensorScope), so distinct allocations are disjoint.
  bool allocations_coexist = false;
};
// ExpansionSite::BlockScaleTmem expands every lane of `facts`.
// ExpansionSite::Tmem expands none: its passes walk metadata and read a
// record's values only where a step uses them.
[[nodiscard]] TmemLifetimeAnalysis
AnalyzeTmemLifetimes(const CtaFacts &, ExpansionSite,
                     const TmemAnalysisOptions & = {});
} // namespace sentryward::frontend::ptx
