#pragma once
#include <initializer_list>
#include <string_view>
#include "sentryward/algorithm/io/source_json.h"
#include "execution.h"
#include "unit_classes.h"
#include "unit_facts.h"
#include <functional>
#include <array>
#include <bitset>
#include <memory>
#include <unordered_map>
#include <algorithm>
namespace sentryward::algorithm { struct UnitQuotient; }
namespace sentryward::frontend::ptx {
enum class MmaOperandRole { A, B, D, ScaleA, ScaleB, SparseMetadata };
struct MmaValueAccess {
  std::uint32_t effect, access;
  MmaOperandRole role;
  std::uint32_t cta_part;
};
// Per instruction id: an atom/red whose effect is independent of the order in which concurrent
// atomics take effect, so order_independent_atomics is not needed for it. It is an integer
// max/min (u32/u64/s32/s64) or and/or/xor (b32/b64): each is an exact, commutative and associative
// update of the element (no rounding), so any order of a set of such updates of one element leaves
// the same value. This holds only when every atom/red of the function is of that one operation and
// type (a max and a min of one element do not commute), and when no returned old value is read (the
// old value an atom returns does depend on the order): its destination is `_` or a register no
// other instruction names. Anything else, or any other atomic in the function, leaves every site
// to the assumption. O(instructions x registers) (one count of the instructions naming each
// register), once per function.
inline std::vector<bool> ExactlyCommutativeAtomics(const Function &function) {
  std::vector<bool> result(function.instructions.size());
  std::optional<std::pair<std::string, std::string>> kind;
  std::vector<std::uint32_t> sites;
  const auto in = [](const std::string &m, std::initializer_list<std::string_view> set) {
    for (const auto x : set) if (m == x) return true;
    return false;
  };
  for (const auto &i : function.instructions) {
    if (i.opcode != "atom" && i.opcode != "red") continue;
    std::optional<std::string> op, type;
    for (const auto &m : i.modifiers) {
      if (in(m, {"max", "min", "and", "or", "xor"})) { if (op) return result; op = m; }
      else if (in(m, {"b32", "b64", "u32", "u64", "s32", "s64"})) { if (type) return result; type = m; }
      else if (!in(m, {"global", "shared", "shared::cta", "shared::cluster", "relaxed", "acquire", "release",
                       "acq_rel", "cta", "cluster", "gpu", "sys"}))
        return result;
    }
    if (!op || !type) return result;
    const bool bitwise = in(*op, {"and", "or", "xor"});
    if (bitwise != (type->front() == 'b')) return result;
    if (kind && *kind != std::pair{*op, *type}) return result;
    kind = std::pair{*op, *type};
    sites.push_back(i.id);
  }
  if (sites.empty()) return result;
  // Per register name, the number of instructions that name it.
  std::unordered_map<std::string_view, std::uint32_t> naming;
  for (const auto &i : function.instructions) {
    std::vector<std::string_view> names(i.registers.begin(), i.registers.end());
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const auto name : names) ++naming[name];
  }
  for (const auto id : sites) {
    const auto &atomic = function.instructions[id];
    bool unread = true;
    for (const auto &destination : atomic.destinations) {
      if (destination == "_") continue;
      const bool own = std::find(atomic.registers.begin(), atomic.registers.end(), destination) !=
                       atomic.registers.end();
      const auto found = naming.find(destination);
      if (found != naming.end() && found->second > (own ? 1U : 0U)) unread = false;
    }
    result[id] = unread;
  }
  return result;
}
// Lowering diagnostics that are reachable undefined behavior (result undefined_behavior):
// the lowering decided them from the concrete values of an executed instruction, and each
// violates a PTX ISA sentence that is explicit ("undefined") or a "must" (PTX is followed
// strictly). docs/output-json.md lists the sentences.
inline bool LoweringUndefinedBehavior(std::string_view code) noexcept {
  // An access whose address depends on a division by zero (PTX div / rem: "Division by zero yields an
  // unspecified, machine-specific value"; slot_resolver.cpp).
  if (code == "division_by_zero_address") return true;
  for (const auto known : {"cp_async_source_size", "tmem_lane_alignment_mismatch",
                           "invalid_bulk_transfer_size", "bulk_reduction_size", "bulk_reduction_alignment",
                           "tmem_address_not_uniform", "tmem_aligned_lanes_missing",
                           "tmem_lifetime_lanes_missing", "tmem_invalid_alloc_size",
                           "tmem_nonuniform_alloc_size", "tmem_nonuniform_dealloc_size",
                           "tmem_increasing_alloc_size", "mma_sparsity_version", "bulk_copy_alignment",
                           "tmem_alloc_destination_outside_shared_window", "tmem_alloc_after_relinquish",
                           "tcgen05_cta_group_mixed", "aligned_lanes_missing", "pointer_out_of_bounds",
                           "st_bulk_size", "warp_collective_nonexistent_lane",
                           "tmem_constant_address_unallocated", "shared_address_outside_window"})
    if (code == known) return true;
  return false;
}
// The diagnostic that decides a stopped lowering's result: the first reachable undefined behavior
// (LoweringUndefinedBehavior), wherever it is, else the first diagnostic. `diagnostics` is a
// nonempty array in lowering order. O(diagnostics).
inline std::size_t DecidingLoweringDiagnostic(const nlohmann::json &diagnostics) {
  for (std::size_t k = 0; k < diagnostics.size(); ++k)
    if (LoweringUndefinedBehavior(diagnostics[k].value("code", std::string()))) return k;
  return 0;
}
// Whether lowering an executed instruction registers its lane at the instruction's .aligned site,
// whose warp participation ModelLowerer checks: barrier.cluster .aligned, tcgen05.wait, tcgen05.ld
// and tcgen05.st, the tcgen05 lifetime operations, tensormap.cp_fenceproxy and the per-lane matrix
// accesses (ldmatrix, stmatrix). A lane whose lowering of such an instruction fails executed it.
bool RegistersAlignedLanes(const Instruction &);
// The participation of a full warp in one occurrence of an .aligned instruction: lanes that
// neither lowered it (`lowered`) nor executed it and failed to lower it (`failed`) are missing,
// which violates .aligned (undefined behavior); with no lane missing but a failed one, the warp's
// participation is incomplete, not undefined. O(32).
struct AlignedParticipation {
  std::vector<std::uint32_t> missing;
  bool incomplete = false;
};
inline AlignedParticipation AlignedSiteParticipation(const std::bitset<32> &lowered, const std::bitset<32> &failed) {
  AlignedParticipation result;
  for (std::uint32_t lane = 0; lane < 32; ++lane)
    if (!lowered.test(lane) && !failed.test(lane)) result.missing.push_back(lane);
  result.incomplete = result.missing.empty() && (failed & ~lowered).any();
  return result;
}
struct MmaValueLayout {
  algorithm::InstId instruction;
  std::uint64_t descriptor, a_base, b_descriptor, d_base;
  bool a_in_tmem;
  std::uint32_t cta_group;
  std::vector<MmaValueAccess> accesses;
  std::array<std::uint64_t,2> scale_bases{};
  // Weight-stationary (.ws): D uses the 128/M lane-group layouts D, E and G.
  bool ws = false;
};
struct LoweringResult {
  algorithm::SourceArtifact artifact;
  nlohmann::json metadata;
  nlohmann::json diagnostics = nlohmann::json::array();
  std::vector<MmaValueLayout> mma_layouts;
  // The consumed CTAs' tensormap.cp_fenceproxy destinations, checked against
  // input tensor maps in run.cpp.
  std::vector<TensormapRegion> tensormap_destinations;
};
// One CTA's execution/provenance is consumed at a time; model storage is
// native. `threads` (--sync-threads): with more than one, a CTA's lanes are
// lowered on that many worker threads and applied in lowering order; the result
// is the one-thread result for every thread count.
class ModelLowerer {
public:
  explicit ModelLowerer(const Module &, const Function &,
                        std::function<void()> poll = {}, bool retain_matrix_layout = false,
                        bool atomics = false, std::size_t threads = 0);
  ~ModelLowerer();
  // The address bridge: (lane of the CTA's facts, record, operand text).
  using ValueAddresses = std::function<std::optional<nlohmann::json>(
      LaneRef, const RecordView&, std::string_view)>;
  // The CTA id is facts.Linear(); the coordinates are facts.frame().SelfCoordinates().
  // `lane_workers`: whether lanes may be lowered on worker threads; false when a
  // bridge query may still build state the workers read (an on-demand value view).
  void AddCta(const CtaFacts &, ValueAddresses = {}, bool lane_workers = true);
  [[nodiscard]] const algorithm::SourceProgram &CurrentProgram() const noexcept;
  // Whether a CTA added so far recorded a lowering diagnostic (Finish returns it: the lowering is incomplete). O(1).
  [[nodiscard]] bool Diagnosed() const noexcept;
  // Cross-CTA class mode, before the first AddCta: only representative CTAs are added, and
  // `quotient` (complete by Finish) says how many units each stands for. Lowering keeps per-CTA
  // occurrence counts and weights them at Finish (cta_count, thread_count, reached_opcodes), weights
  // the Finish-time diagnostics by their unit, re-renders per-CTA violation texts for every member,
  // checks unit closure and records the required orders' Add/Finish boundary.
  void TrackUnits(algorithm::UnitQuotient *quotient) noexcept;
  [[nodiscard]] LoweringResult Finish();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace sentryward::frontend::ptx
