#pragma once
// Cross-CTA unit-relative value lifting: in class mode, the members' values are
// lifted from their class representative's.
//
// In lifting mode the scalar-fold lowering keeps the unit coordinate symbolic.
// Every BlockIndex leaf becomes the parameter "%unit.ctaid.<axis>", spelled
// "%unit.ctaid.<axis>+<k>" for a CTA k CTAs from its unit's origin along the
// axis (its %cluster_ctaid), so a body depends on the unit origin only, never
// on which rank of the unit it came from. In class mode only the
// representative units are analysed. At consolidation every representative
// body is instantiated for its own unit in place and, for every member of its
// class, appended as a copy: the parameters become the unit's coordinates,
// representative-absolute global offsets move by the unit's δ and CTA-owned
// pointer provenance is renamed to the unit's CTA ids. A body the
// instantiation cannot reproduce exactly refuses lifting
// (scalar_fold_unit_parameter_unsupported), and the driver restarts the launch
// per unit.
//
// The site counters count, per analysis attempt (AnalysisScope), where a
// BlockIndex value was declined (read as unknown) or read numerically. They
// are incremented only at BlockIndex hits; the fold and the driver compare
// them before and after a stage to decide whether lifting is refused.
#include "sentryward/support/analysis_scope.h"

#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace sentryward::value_analysis {
enum class UnitSite : std::uint8_t {
  FoldKnown,             // knownAt() on BlockIndex: declined (unknown)
  FoldBindingKnown,      // knownAt() through a BlockIndex leaf binding: numeric
  FoldSpecialization,    // the lowering's ScalarSpecialization: declined (no literal)
  FoldTemplateLeaf,      // the lowering's PureSourceTemplates coordinate leaf: declined
  ValueSpecialization,   // ScalarSpecialization outside lifting (value passes, matchers): numeric
  ValueTemplateLeaf,     // PureSourceTemplates leaf outside lifting (view normalization): numeric
  // A numeric read on an enabled class-invariant axis (InvariantBlockAxes) by any of the sites above: every
  // member of every class reads the representative's literal there, so it is no lifting hazard.
  InvariantRead,
  Count
};
inline constexpr std::size_t kUnitSiteCount = static_cast<std::size_t>(UnitSite::Count);

// Class-invariant coordinates (trip-count classes). In class mode the members of a class share
// the representative's structure; a class formed by trip count has members that share the block
// coordinate that sets the trip count. The invariant axes (bit 1<<axis): the block axes on which
// every member's unit origin equals its representative's, in every class with members. A CTA of a
// member then has, on such an axis, the coordinate of the representative's CTA of the same rank
// (same rank offsets), so a numeric read of that coordinate in any analysed CTA's value view reads
// every member's own literal. ClassLifting computes them (UnitLifting::invariant_axes); the route
// selector (run_lifting.hpp, SelectInvariantCoordinates) enables them only for an attempt whose
// per-unit re-run is over the per-unit value budget; otherwise they are 0 here and every numeric
// read refuses lifting.

// The attempt's lifting state: the site counters, the audited row widths
// (UnitRowModuli) and the enabled class-invariant axes.
struct UnitLiftingState {
  std::array<std::atomic<std::uint64_t>, kUnitSiteCount> sites{};
  std::map<std::string, std::set<std::uint64_t>> row_moduli;
  std::atomic<std::uint8_t> invariant_axes{0};
};
inline UnitLiftingState &CurrentUnitLiftingState() {
  return AnalysisScope::Current().Local<UnitLiftingState>();
}
inline std::array<std::atomic<std::uint64_t>, kUnitSiteCount> &UnitSiteCounters() {
  return CurrentUnitLiftingState().sites;
}
inline void NoteUnitSite(UnitSite site, std::uint64_t n = 1) {
  UnitSiteCounters()[static_cast<std::size_t>(site)].fetch_add(n, std::memory_order_relaxed);
}
// The enabled class-invariant block axes of this attempt, 0 when off. O(1).
inline std::uint8_t InvariantBlockAxes() {
  return CurrentUnitLiftingState().invariant_axes.load(std::memory_order_relaxed);
}
// A numeric BlockIndex read on `axis` by a site that would note `site`: an InvariantRead when the
// axis is class-invariant (the read is no lifting hazard), else `site`. Returns whether invariant. O(1).
inline bool NoteBlockRead(UnitSite site, unsigned axis) {
  const bool invariant = axis < 3 && ((InvariantBlockAxes() >> axis) & 1u);
  NoteUnitSite(invariant ? UnitSite::InvariantRead : site);
  return invariant;
}
inline std::array<std::uint64_t, kUnitSiteCount> UnitSiteCounts() {
  std::array<std::uint64_t, kUnitSiteCount> counts{};
  const auto &sites = UnitSiteCounters();
  for (std::size_t i = 0; i < kUnitSiteCount; ++i)
    counts[i] = sites[i].load(std::memory_order_relaxed);
  return counts;
}

// Audited row widths: the only modulus applied to an absolute
// global offset in the value passes and the fold is a row map's row width R
// (PureSourceTemplates: an initial-memory 2-D matrix leaf's coordinate is its
// absolute offset, and row maps take coordinate / R). Per allocation, the row
// widths of such leaves (a superset of the anchors used): every member's δ of
// the allocation must be a multiple of each (checked in run.cpp after value
// analysis). Value analysis is single-threaded.
inline std::map<std::string, std::set<std::uint64_t>> &UnitRowModuli() {
  return CurrentUnitLiftingState().row_moduli;
}

// The launch geometry and class tables lifting needs
// (ScalarFoldOptions::unit_lifting), consolidated as described at the top of
// this file.
struct UnitLifting {
  using Origin = std::array<std::uint64_t, 3>;
  std::array<std::uint64_t, 3> grid{1, 1, 1}, unit_shape{1, 1, 1};
  // A class's per-iteration offset of one global allocation (algorithm::PiecewiseDelta with a
  // complete, disjoint footprint): the representative's bytes of the allocation that each piece's
  // slot sites access, as sorted, disjoint intervals [begin[k], end[k]) of piece piece[k]. Shared
  // by the class's members.
  struct PieceFootprint {
    std::vector<std::uint64_t> begin, end;
    std::vector<std::uint32_t> piece;
  };
  // One member's per-iteration offset of an allocation: its δ per piece of the class footprint.
  // A representative byte x of the allocation moves to x + delta[piece of x]; the fold moves a cell,
  // output region or slot constant only when every piece its bytes meet gives one δ.
  struct PieceDelta {
    std::shared_ptr<const PieceFootprint> footprint;
    std::vector<std::int64_t> delta;
  };
  struct Member {
    Origin origin{};                             // the member unit's first CTA (its %unit.ctaid)
    std::map<std::string, std::int64_t> delta;   // per global allocation, keyed as ConstantRegion::allocation
    std::map<std::uint64_t, std::uint64_t> ctas; // representative CTA linear id -> the member's (same rank)
    // Allocations whose δ differs between the class's pieces for this member (keyed as `delta`, which
    // then has no entry for them): the per-iteration offset.
    std::map<std::string, PieceDelta> pieces;
  };
  // Per representative unit origin: its members in unit order. A
  // representative of a class without members has no entry.
  std::map<Origin, std::vector<Member>> members;
  // The allocations (keyed as Member::delta) whose δ in some member is the valued δ (its exact
  // offsets, with table atoms at the member's own elements) and differs from the forms' δ (the
  // constant parts of its abstract footprints, the element offsets of its atoms). A symbolic
  // position (SymbolicPosition: constant + sum of coefficient x atom) of such an allocation, or over
  // an atom of one, is not the representative's position moved by δ: its atoms move to the member's
  // elements by their own δ, and the valued δ of the allocation already contains the change of
  // their values. The fold reads such a position at its exact cell or refuses lifting.
  std::set<std::string> valued_shifted;
  // Some member's exact global offsets are not its representative's moved by one δ per allocation
  // (class mode's table atoms admitted it on the forms of its addresses): no value stage lifts.
  bool valued_unliftable = false;
  // The CTAs whose value view was built, when later founders built none (SuspendValues); the
  // per-unit re-run's estimate then scales from these. Nullopt: every analysed CTA has one.
  std::optional<std::uint64_t> value_view_ctas;
  // The block axes on which every class's members share the representative's unit origin
  // (7 when no class has members). Route state of class-invariant coordinates (run_lifting.hpp:
  // SelectInvariantCoordinates, KeepInvariantCoordinates, RetryFoldWithInvariantCoordinates), not
  // part of the class tables: whether the route is available (the per-unit re-run is over the
  // per-unit value budget), whether it is on (the lowering reads InvariantBlockAxes and
  // `invariant_enabled`), the estimate the selector compared and whether the fold was retried.
  std::uint8_t invariant_axes = 7;
  mutable bool invariant_available = false, invariant_enabled = false, invariant_fold_retry = false;
  std::uint64_t invariant_estimate = 0;
};
// Exact TMA region reads inside template projections whose members may not share the prototype's
// address (scalar_lowering_reads.hpp, sharedProjectedAddress): per process, so that a count from an
// attempt whose lifting refused survives into the per-unit re-run's report. Statistics only.
inline std::atomic<std::uint64_t> &ExactRegionProjectionGuards() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline constexpr std::string_view kUnitCoordinatePrefix = "%unit.ctaid.";
// "%unit.ctaid.<axis>" or "%unit.ctaid.<axis>+<offset>".
inline std::string UnitCoordinateParameter(unsigned axis, std::uint64_t offset) {
  std::string name(kUnitCoordinatePrefix);
  name += "xyz"[axis];
  if (offset) name += '+' + std::to_string(offset);
  return name;
}
// A unit parameter's axis (0-2) and its CTA's offset from the unit's origin along it.
struct UnitCoordinate {
  unsigned axis = 0;
  std::uint64_t offset = 0;
};
// The inverse of UnitCoordinateParameter; nullopt for any other spelling.
inline std::optional<UnitCoordinate> ParseUnitCoordinateParameter(std::string_view name) {
  if (!name.starts_with(kUnitCoordinatePrefix) || name.size() == kUnitCoordinatePrefix.size()) return std::nullopt;
  const auto axis = std::string_view("xyz").find(name[kUnitCoordinatePrefix.size()]);
  if (axis == std::string_view::npos) return std::nullopt;
  UnitCoordinate parameter{static_cast<unsigned>(axis), 0};
  const auto rest = name.substr(kUnitCoordinatePrefix.size() + 1);
  if (rest.empty()) return parameter;
  if (rest.front() != '+') return std::nullopt;
  const auto parsed = std::from_chars(rest.data() + 1, rest.data() + rest.size(), parameter.offset);
  if (parsed.ec != std::errc{} || parsed.ptr != rest.data() + rest.size()) return std::nullopt;
  return parameter;
}
} // namespace sentryward::value_analysis
