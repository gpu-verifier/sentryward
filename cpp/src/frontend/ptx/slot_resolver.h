#pragma once
// Pure slot resolution. Memory and Tma resolve one access but append each
// table write as an intern step instead of applying it, and catch any
// exception at their entry. The outcome -- the steps in write order and the
// terminal footprint or the original exception -- is committed by
// UnitInterner::Commit at the Resources::Memory/Tma call site, so the tables,
// results and exceptions are those of applying each write immediately.
//
// Exactness: the bodies read back only bindings of their own steps, and
// read them from the step (a stored binding equals its step); every bridge or
// extractor call precedes every step, so deferring the writes only lets pure
// memo work run past a would-be alias_scope_conflict.
// The memos (memory resources, the extractor) are per instance.
#include "resources.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sentryward::frontend::ptx {
class AddressValueExtractor;

class SlotResolver {
public:
  // `core`: the Resources whose values, owners, lane caches and records the
  // bodies read; it owns this resolver.
  SlotResolver(Resources &core, SlotConfig config);
  ~SlotResolver();
  SlotResolver(const SlotResolver &) = delete;
  SlotResolver &operator=(const SlotResolver &) = delete;
  // Each runs inside a FactSource::SlotScope and writes no table.
  [[nodiscard]] SlotOutcome<ResolvedFootprint> Memory(const RecordView &, const MemoryRequest &);
  [[nodiscard]] SlotOutcome<ResolvedTma> Tma(const RecordView &, const TmaRequest &);

private:
  struct MemoryResourceInfo {
    std::string space, object;
    std::uint64_t base = 0;
    std::optional<std::uint64_t> extent;
  };
  SlotTerminal<ResolvedFootprint> MemoryBody(const RecordView &, const MemoryRequest &, std::vector<SlotStep> &prefix,
                                             FallbackUse &fallback);
  ResolvedTma TmaBody(const RecordView &, const TmaRequest &, std::vector<SlotStep> &steps,
                      FallbackUse &fallback);
  // The binding step of `bytes` at `offset` in `resource` (or in the pointer
  // resource whose concrete allocation it names): checks captured extents and
  // adds the concrete allocation's base; memoized per resource.
  ConstantStep MemoryResource(std::string resource, std::uint64_t offset, std::uint64_t bytes);
  // The address-value extractor's expression for `operand` on the active lane
  // (the extractor is created on first use). Each Definition it requests is
  // read with the requested lane active; the active lane is then restored.
  std::optional<nlohmann::json> ExtractAddress(const RecordView &, std::string_view operand);
  // The CTA whose shared window a generic pointer names when Resources::GenericOwner finds none
  // and its definition chain reaches a 64-bit load from .local memory: the owner of the operand of
  // the exact .local store that load reads back (slot_resolver.cpp). Only consulted after
  // GenericOwner declines.
  std::optional<std::uint32_t> LocalPointerOwner(const RecordView &, std::string_view, unsigned depth = 0);
  std::optional<std::uint32_t> LocalLoadOwner(const RecordView &, const Instruction &,
                                              const std::vector<std::string> &, unsigned depth);
  // The exact .local store a load of `bytes` bytes reads back: its record and stored operand.
  std::optional<std::pair<RecordView, std::string>> LocalReachingStore(const RecordView &, const Instruction &,
                                                                        const std::vector<std::string> &, std::uint32_t bytes);
  // Known bits (value, mask) of an operand of the active lane's record (slot_resolver.cpp).
  Resources::KnownBits AddressKnownBits(const RecordView &, std::string_view, unsigned width);
  // The integer div / rem whose divisor was 0 at its execution (PTX: "Division by zero yields an
  // unspecified, machine-specific value") that an operand with no value at the active lane's record
  // is a function of, through integer arithmetic that keeps the dependence (slot_resolver.cpp):
  // that division's instruction id; nothing otherwise.
  std::optional<std::uint32_t> DivisionByZeroSource(const RecordView &, std::string_view);
  // Throws the undefined behavior division_by_zero_address when `operand` (the address or a TMA
  // coordinate of the access at `e`) has no value and is such a function.
  void CheckDivisionByZeroAddress(const RecordView &e, std::string_view operand, std::string_view role);
  // Per lane path: the trace positions whose instruction may write .local memory (built once, in
  // trace order); the answers of the active lane (cleared when the lane changes).
  struct LocalWrites {
    std::size_t indexed = 0;
    std::vector<std::size_t> positions;
  };
  std::unordered_map<PathKey, LocalWrites, PathKeyHash> local_writes_;
  std::optional<LaneRef> local_owner_lane_;
  std::map<DynamicKey, std::optional<std::uint32_t>> local_owners_;
  // The tensor map of `operand`; `descriptor` receives its key (or
  // "explicit:" + the contract's descriptor).
  const nlohmann::json &TensorMap(const RecordView &, std::string_view, const nlohmann::json &contract,
                                  const nlohmann::json *dynamic_tensor_maps, std::string &descriptor) const;
  Resources &core_;
  SlotConfig config_;
  std::unique_ptr<AddressValueExtractor> address_values_;
  std::unordered_map<std::string, MemoryResourceInfo> memory_resources_;
  // Whether the entry has an integer div / rem at all (DivisionByZeroSource skips its walk if not).
  std::optional<bool> has_integer_division_;
};
} // namespace sentryward::frontend::ptx
