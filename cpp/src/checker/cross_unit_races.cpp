#include "sentryward/algorithm/checker/cross_unit_races.h"

#include "sentryward/algorithm/memory/model.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sentryward::algorithm {
namespace {
using I = address_solver::Int;
using Status = CrossUnitOutcome::Status;

struct Interval {
  I lo, hi; // [lo, hi)
};
// Sorted, disjoint, merged intervals.
std::vector<Interval> Merge(std::vector<Interval> intervals) {
  std::sort(intervals.begin(), intervals.end(), [](const Interval &a, const Interval &b) { return a.lo < b.lo; });
  std::vector<Interval> merged;
  for (const auto &x : intervals)
    if (!merged.empty() && x.lo <= merged.back().hi) merged.back().hi = std::max(merged.back().hi, x.hi);
    else merged.push_back(x);
  return merged;
}
// Whether a and (b shifted by d) share a byte; both sorted and disjoint (linear merge).
bool Meet(const std::vector<Interval> &a, const std::vector<Interval> &b, I d) {
  std::size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    const I blo = b[j].lo + d, bhi = b[j].hi + d;
    if (a[i].hi <= blo) ++i;
    else if (bhi <= a[i].lo) ++j;
    else return true;
  }
  return false;
}
// Parts on one allocation, sorted by lo, with a max-hi tree (interval queries).
struct PartIndex {
  std::vector<std::size_t> parts; // indexes into the global part list
  std::vector<Interval> spans;
  std::vector<I> maximum;
  std::size_t leaves = 1;
  void Build() {
    std::vector<std::size_t> order(parts.size());
    for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return spans[a].lo < spans[b].lo; });
    std::vector<std::size_t> p(order.size());
    std::vector<Interval> s(order.size());
    for (std::size_t k = 0; k < order.size(); ++k) {
      p[k] = parts[order[k]];
      s[k] = spans[order[k]];
    }
    parts = std::move(p);
    spans = std::move(s);
    while (leaves < spans.size()) leaves *= 2;
    maximum.assign(2 * leaves, -(I(1) << 126));
    for (std::size_t k = 0; k < spans.size(); ++k) maximum[leaves + k] = spans[k].hi;
    for (std::size_t k = leaves; k-- > 1;) maximum[k] = std::max(maximum[2 * k], maximum[2 * k + 1]);
  }
  // Visits every k with spans[k] ∩ [lo, hi) ≠ ∅; the visitor returns false to stop.
  template <class Visit> bool Query(I lo, I hi, Visit &&visit) const {
    const auto walk = [&](auto &&self, std::size_t node, std::size_t begin, std::size_t end) -> bool {
      if (begin >= spans.size() || spans[begin].lo >= hi || maximum[node] <= lo) return true;
      if (end - begin == 1) return visit(begin); // maximum[node] == spans[begin].hi > lo
      const auto middle = begin + (end - begin) / 2;
      return self(self, 2 * node, begin, middle) && self(self, 2 * node + 1, middle, end);
    };
    return walk(walk, 1, 0, leaves);
  }
};
Interval Span(const CrossUnitPart &part) {
  const auto [lo, hi] = FootprintSpan(part.family, part.footprint);
  return {lo, hi};
}
// The byte ranges of a part's members, [offset + step x m, + bytes) for m in the family (a strided
// region's member is its bounding range, a superset), appended to `out` as one interval per run of
// members that touch or overlap: a dense family (|step| <= bytes) is its span, a sparse one one
// interval per member. False, appending nothing, when that would exceed `budget` intervals.
// O(intervals appended).
bool AppendMemberBytes(const CrossUnitPart &part, std::size_t budget, std::vector<Interval> &out) {
  const auto &fp = part.footprint;
  const I step = fp.step < 0 ? -fp.step : fp.step, bytes = I(fp.bytes);
  if (part.family.count <= 1 || step <= bytes) {
    if (out.size() + 1 > budget) return false;
    out.push_back(Span(part));
    return true;
  }
  if (out.size() + part.family.count > budget) return false;
  for (std::uint64_t m = 0; m < part.family.count; ++m) {
    const I lo = fp.offset + fp.step * I(part.family.first_member + m);
    out.push_back({lo, lo + bytes});
  }
  return true;
}
// Exact member byte sets of a part group with at most this many intervals per set; a larger group
// keeps only its span hulls (the refinement below then decides every translation).
constexpr std::size_t kMemberIntervalBudget = std::size_t(1) << 20;
// The refinement work one test of two merged member sets is charged: one refinement per this many
// intervals merged (a family refinement visits the members of its pair).
constexpr std::size_t kMemberIntervalsPerRefinement = 1024;
// A part group's units on one allocation: (δ, unit index in the class), sorted.
using Deltas = std::vector<std::pair<std::int64_t, std::uint32_t>>;
// The runs of equal δ of a sorted list whose distinct values are first + step * k: run k holds
// positions [starts[k], starts[k + 1]). Nullopt when the distinct values are no progression.
struct Progression {
  std::vector<std::size_t> starts;
  I first = 0, step = 0; // step 0: one value
};
std::optional<Progression> AsProgression(const Deltas &list) {
  if (list.empty()) return std::nullopt;
  Progression result;
  result.first = list.front().first;
  for (std::size_t k = 0; k < list.size(); ++k) {
    if (k > 0 && list[k].first == list[k - 1].first) continue;
    const auto value = I(list[k].first);
    if (result.starts.size() == 1) result.step = value - result.first;
    else if (result.starts.size() > 1 && value - I(list[result.starts.back()].first) != result.step)
      return std::nullopt;
    result.starts.push_back(k);
  }
  result.starts.push_back(list.size());
  return result;
}
// The window search over two progressions with one step s (a one-value list takes the other's):
// δ_v - δ_u = base + s * t for value indexes l - k = t, so the window low < d < high is one range
// of t for every u. Per t, its first unit pair in the search order (u by position, then v by
// position) that is neither one unit of one class nor the two representatives; the pairs in that
// order. O(|du| + |dv| + T log T) for the T < |du| + |dv| translations (t = 0 of one class scans
// its runs for two distinct units).
std::vector<std::pair<std::size_t, std::size_t>> FirstPairs(const Deltas &du, const Progression &pu, const Deltas &dv,
                                                            const Progression &pv, I step, I low, I high,
                                                            bool same_class) {
  const I n = I(pu.starts.size() - 1), m = I(pv.starts.size() - 1), base = pv.first - pu.first;
  I lowest = -(n - 1), highest = m - 1;
  if (step > 0) {
    lowest = std::max(lowest, FloorDiv(low - base, step) + 1);
    highest = std::min(highest, -FloorDiv(base - high, step) - 1);
  } else if (!(low < base && base < high)) {
    return {};
  }
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  for (I t = lowest; t <= highest; ++t) {
    bool found = false;
    for (I k = t < 0 ? -t : I(0); !found && k < n && k + t < m; ++k) {
      const auto u = static_cast<std::size_t>(k), v = static_cast<std::size_t>(k + t);
      for (auto p = pu.starts[u]; !found && p < pu.starts[u + 1]; ++p)
        for (auto q = pv.starts[v]; q < pv.starts[v + 1]; ++q) {
          const auto i = du[p].second, j = dv[q].second;
          if ((same_class && i == j) || (i == 0 && j == 0)) continue;
          pairs.emplace_back(p, q);
          found = true;
          break;
        }
    }
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}
// Unit-private spaces (owner-qualified or per thread): never shared across units.
bool UnitPrivateSpace(std::string_view space) noexcept {
  return space == "shared" || space == "local" || space == "tensor" || space == "register" || space == "param" ||
         space == "const" || space.starts_with("shared::");
}
} // namespace

CrossUnitOutcome CheckCrossUnitPass(std::span<const CrossUnitPart> parts, const UnitQuotient &quotient,
                                    MemoryModel &model, const CrossUnitLimits &limits) {
  std::uint64_t unit_pairs = 0, refinements = 0, decisions = 0; // the work counted against `limits`
  const auto outcome = [](Status status, std::string reason) {
    CrossUnitOutcome result;
    result.status = status;
    result.reason = std::move(reason);
    return result;
  };
  const auto unknown = [&](std::string reason) { return outcome(Status::kUnknown, std::move(reason)); };
  const auto cap = [&](std::string reason) { return outcome(Status::kCap, std::move(reason)); };
  // No member unit: every unit pair is a representative pair (the normal checker's).
  if (!quotient.Shared()) return {};
  const auto shared_class = [&](std::uint32_t klass) { return quotient.classes.at(klass).units.size() > 1; };

  // Global parts, by allocation and part group; per alias the allocations that use it. A part group
  // is a class, or one piece of a class's piecewise δ on the allocation (UnitQuotient::PiecewiseDelta).
  struct PartGroup {
    std::uint32_t klass = 0, piece = 0; // piece kWhole: the class's one δ
    auto operator<=>(const PartGroup &) const = default;
  };
  constexpr std::uint32_t kWhole = UINT32_MAX;
  struct GroupParts {
    PartIndex all;
    std::vector<std::size_t> writes;
    std::vector<Interval> write_hull, all_hull;
    // The bytes of every member of the write parts / of all parts (AppendMemberBytes), merged;
    // `members` false when over kMemberIntervalBudget. They refine the span hulls: a translation
    // whose member sets do not meet has no overlapping pair (each part's bytes lie in them).
    std::vector<Interval> write_members, all_members;
    bool members = false;
  };
  std::map<std::string, std::map<PartGroup, GroupParts>> by_allocation;
  // Lookup parts (no constant span), by allocation and class.
  std::map<std::string, std::map<std::uint32_t, std::vector<std::size_t>>> lookups;
  // The piece of each lookup part on an allocation with a piecewise δ in its class (its site's).
  std::map<std::size_t, std::uint32_t> lookup_pieces;
  std::map<std::string, std::set<std::string>> alias_allocations;
  std::map<std::string, bool> alias_write, alias_shared;
  bool unplaced = false, unplaced_write = false, unplaced_shared = false, any_shared_global = false,
       any_global_write = false;
  // Placed global writes by storage, (space, allocation) and (space, alias): whether one of them is
  // in a shared class.
  std::map<std::pair<std::string, std::string>, bool> placed_writes, placed_write_aliases;
  const auto note_write = [](auto &table, std::pair<std::string, std::string> key, bool shared) {
    const auto [found, added] = table.try_emplace(std::move(key), shared);
    if (!added) found->second = found->second || shared;
  };
  // Unplaceable reads on known storage (MemoryModel::familyStorage) and their class's sharing.
  struct StoredRead {
    FamilyStorage storage;
    bool shared = false;
  };
  std::vector<StoredRead> stored_reads;
  // The allocations some placeable global part writes: a pair on any other one holds no write.
  std::set<std::string> written;
  for (const auto &part : parts)
    if (part.write && !part.footprint.empty && part.family.count && part.footprint.space == "global" &&
        !part.footprint.allocation.empty())
      written.insert(part.footprint.allocation);
  for (std::size_t k = 0; k < parts.size(); ++k) {
    const auto &part = parts[k];
    const auto &fp = part.footprint;
    if (fp.empty || part.family.count == 0) continue;
    if (UnitPrivateSpace(fp.space)) continue;
    const auto klass = quotient.units.at(quotient.UnitOf(part.cta)).klass;
    const bool shared = shared_class(klass);
    const bool lookup = !fp.symbolic.empty() && !fp.gathers.empty();
    if (fp.space != "global" || fp.allocation.empty() || (!fp.symbolic.empty() && !lookup) || !fp.affine) {
      // Not placeable against a translated copy. A read whose storage is known (every member's
      // binding names its space, allocation and alias; its offsets may be data, as an opaque TMA
      // region's) meets only accesses on that storage: the address models separate two allocations
      // of a known space without a shared alias scope (Layer 0; the family checker drops such reads
      // alike). It is checked against the placed writes below. Any other part may meet any other
      // unit's global access.
      if (!part.write)
        if (auto storage = model.familyStorage(part.family); storage && KnownSpace(storage->space)) {
          if (UnitPrivateSpace(storage->space)) continue;
          any_shared_global |= shared;
          stored_reads.push_back({std::move(*storage), shared});
          continue;
        }
      unplaced = true;
      unplaced_write |= part.write;
      unplaced_shared |= shared;
      continue;
    }
    any_shared_global |= shared;
    any_global_write |= part.write;
    if (part.write) {
      note_write(placed_writes, {fp.space, fp.allocation}, shared);
      if (!fp.alias.empty()) note_write(placed_write_aliases, {fp.space, fp.alias}, shared);
    }
    if (!fp.alias.empty()) {
      alias_allocations[fp.alias].insert(fp.allocation);
      alias_write[fp.alias] = alias_write[fp.alias] || part.write;
      alias_shared[fp.alias] = alias_shared[fp.alias] || shared;
    }
    if (!written.contains(fp.allocation)) continue;
    const auto &pieces = quotient.classes.at(klass).pieces;
    if (lookup) {
      // A lookup part is placed by one δ per object (the groups of the lookup pass); on an allocation
      // with a piecewise δ, by its piece's δ, which only the exact pass below places.
      for (const auto &g : fp.gathers)
        if (pieces.contains(g.object)) return unknown("piecewise_lookup:" + g.object);
      if (const auto found = pieces.find(fp.allocation); found != pieces.end()) {
        const auto piece = part.site ? found->second.PieceOf(*part.site) : std::nullopt;
        if (!piece) return unknown("piece_unknown:" + fp.allocation);
        lookup_pieces.emplace(k, *piece);
      }
      lookups[fp.allocation][klass].push_back(k);
      continue;
    }
    PartGroup group{klass, kWhole};
    if (const auto found = pieces.find(fp.allocation); found != pieces.end()) {
      const auto piece = part.site ? found->second.PieceOf(*part.site) : std::nullopt;
      if (!piece) return unknown("piece_unknown:" + fp.allocation);
      group.piece = *piece;
    }
    auto &entry = by_allocation[fp.allocation][group];
    entry.all.parts.push_back(k);
    entry.all.spans.push_back(Span(part));
    if (part.write) entry.writes.push_back(k);
  }
  // An unplaceable read on known storage paired with a member unit's placed write on that storage
  // (its allocation, or its alias scope), or a member unit's read with such a write: Unknown. Its
  // other pairs are on other storage, or reads.
  for (const auto &read : stored_reads) {
    const auto &storage = read.storage;
    const auto meets = [&](const auto &table, const std::string &name) {
      const auto found = table.find(std::pair{storage.space, name});
      return found != table.end() && (read.shared || found->second);
    };
    if (meets(placed_writes, storage.allocation) || (!storage.alias.empty() && meets(placed_write_aliases, storage.alias)))
      return unknown("unplaced_read_written:" + storage.allocation);
  }
  // Any other unplaceable global access paired with a member unit's access, one of them a write (an
  // Unknown involving a member restarts per unit).
  if (unplaced && (unplaced_shared || any_shared_global) && (unplaced_write || any_global_write))
    return unknown("unplaced_global_access");
  // Different allocations sharing an alias are Unknown to ClassifyFamilyOverlap (family_access.cpp).
  for (const auto &[alias, allocations] : alias_allocations)
    if (allocations.size() > 1 && alias_write[alias] && alias_shared[alias])
      return unknown("alias_group:" + alias);

  for (auto &[allocation, groups] : by_allocation) {
    // δ of every unit of every part group with parts here, sorted (the window search), and its runs
    // when the distinct values form a progression.
    std::map<PartGroup, Deltas> deltas;
    std::map<PartGroup, std::optional<Progression>> progressions;
    for (auto &[group, entry] : groups) {
      entry.all.Build();
      std::vector<Interval> writes;
      for (const auto k : entry.writes) writes.push_back(Span(parts[k]));
      entry.write_hull = Merge(std::move(writes));
      entry.all_hull = Merge(entry.all.spans);
      {
        std::vector<Interval> write_members, all_members;
        bool within = true;
        for (std::size_t k = 0; within && k < entry.all.parts.size(); ++k) {
          const auto &part = parts[entry.all.parts[k]];
          within = AppendMemberBytes(part, kMemberIntervalBudget, all_members) &&
                   (!part.write || AppendMemberBytes(part, kMemberIntervalBudget, write_members));
        }
        entry.members = within;
        if (within) {
          entry.write_members = Merge(std::move(write_members));
          entry.all_members = Merge(std::move(all_members));
        }
      }
      const auto &c = quotient.classes.at(group.klass);
      auto &list = deltas[group];
      list.reserve(c.units.size());
      for (std::size_t i = 0; i < c.units.size(); ++i) {
        if (i == 0) {
          list.emplace_back(0, 0);
          continue;
        }
        if (group.piece != kWhole) {
          list.emplace_back(c.pieces.at(allocation).delta.at(group.piece).at(i), static_cast<std::uint32_t>(i));
          continue;
        }
        if (i >= c.delta.size()) return unknown("delta_missing:" + allocation);
        const auto found = c.delta[i].find(allocation);
        if (found == c.delta[i].end()) return unknown("delta_missing:" + allocation);
        list.emplace_back(found->second, static_cast<std::uint32_t>(i));
      }
      std::sort(list.begin(), list.end());
      progressions[group] = AsProgression(list);
    }
    // Two pieces of one class in one of its member units: the representative's own check placed them
    // at d = 0, the member moves them apart by d = δ_u(Q) - δ_u(P). Their pairs may be ordered within
    // the unit, which this pass does not know, so any overlap with a write is Unknown. Each d once.
    for (const auto &[g, P] : groups) {
      if (g.piece == kWhole || P.write_hull.empty()) continue;
      const auto &table = quotient.classes.at(g.klass).pieces.at(allocation);
      for (const auto &[h, Q] : groups) {
        if (h.klass != g.klass || h.piece == g.piece) continue;
        std::unordered_set<std::int64_t> memo;
        for (std::size_t i = 1; i < table.delta.at(g.piece).size(); ++i) {
          std::int64_t d;
          if (__builtin_sub_overflow(table.delta.at(h.piece).at(i), table.delta.at(g.piece).at(i), &d))
            return unknown("delta_overflow:" + allocation);
          if (++unit_pairs > limits.unit_pairs) return cap("unit_pairs");
          if (d == 0 || !memo.insert(d).second) continue;
          if (!Meet(P.write_hull, Q.all_hull, I(d))) continue;
          if (P.members && Q.members) {
            refinements += (P.write_members.size() + Q.all_members.size()) / kMemberIntervalsPerRefinement;
            if (refinements > limits.refinements) return cap("refinements");
            if (!Meet(P.write_members, Q.all_members, I(d))) continue;
          }
          for (const auto k : P.writes) {
            const auto &p = parts[k];
            const auto span = Span(p);
            std::optional<CrossUnitOutcome> found;
            Q.all.Query(span.lo - I(d), span.hi - I(d), [&](std::size_t index) {
              const auto &q = parts[Q.all.parts[index]];
              if (++refinements > limits.refinements) {
                found = cap("refinements");
                return false;
              }
              auto shifted = q.footprint;
              shifted.offset += I(d);
              const auto relation = ClassifyFamilyOverlap(p.family, p.footprint, q.family, shifted);
              if (!relation.overlap.empty() || !relation.unknown.empty()) {
                found = unknown("piece_overlap:" + allocation);
                return false;
              }
              return true;
            });
            if (found) return std::move(*found);
          }
        }
      }
    }
    for (const auto &[a, A] : groups) {
      if (A.write_hull.empty()) continue;
      for (const auto &[b, B] : groups) {
        if (B.all_hull.empty() || (!shared_class(a.klass) && !shared_class(b.klass))) continue;
        // d = δ_v - δ_u must lie strictly between these for the hulls to meet.
        const I low = A.write_hull.front().lo - B.all_hull.back().hi;
        const I high = A.write_hull.back().hi - B.all_hull.front().lo;
        const auto &du = deltas.at(a), &dv = deltas.at(b);
        // The translation d = δ_v - δ_u of the unit pair at positions (p_u, p_v); nullopt on overflow.
        const auto translation = [&](std::size_t p_u, std::size_t p_v) -> std::optional<std::int64_t> {
          std::int64_t d;
          if (__builtin_sub_overflow(dv[p_v].first, du[p_u].first, &d)) return std::nullopt;
          return d;
        };
        // Decides translation d for the unit pair at positions (p_u, p_v): nullopt when disjoint.
        const auto decide = [&](std::size_t p_u, std::size_t p_v, std::int64_t d) -> std::optional<CrossUnitOutcome> {
          const auto [delta_u, i] = du[p_u];
          const auto [delta_v, j] = dv[p_v];
          if (!Meet(A.write_hull, B.all_hull, I(d))) return std::nullopt;
          if (A.members && B.members) {
            refinements += (A.write_members.size() + B.all_members.size()) / kMemberIntervalsPerRefinement;
            if (refinements > limits.refinements) return cap("refinements");
            if (!Meet(A.write_members, B.all_members, I(d))) return std::nullopt;
          }
          // Exact: every write part of A against the parts of B whose translated span meets it.
          for (const auto k : A.writes) {
            const auto &p = parts[k];
            const auto span = Span(p);
            std::optional<CrossUnitOutcome> found;
            B.all.Query(span.lo - I(d), span.hi - I(d), [&](std::size_t index) {
              const auto &q = parts[B.all.parts[index]];
              if (++refinements > limits.refinements) {
                found = cap("refinements");
                return false;
              }
              auto shifted = q.footprint;
              shifted.offset += I(d);
              auto relation = ClassifyFamilyOverlap(p.family, p.footprint, q.family, shifted);
              if (!relation.unknown.empty()) {
                found = unknown("family_overlap_unknown:" + allocation);
                return false;
              }
              for (const auto &r : relation.overlap)
                if (const auto witness = r.witness()) {
                  CrossUnitOutcome race;
                  race.status = Status::kRace;
                  race.first_part = k;
                  race.second_part = B.all.parts[index];
                  race.first_member = witness->first;
                  race.second_member = witness->second;
                  const auto &ca = quotient.classes.at(a.klass), &cb = quotient.classes.at(b.klass);
                  race.first_unit = ca.units.at(i);
                  race.second_unit = cb.units.at(j);
                  race.first_delta = delta_u;
                  race.second_delta = delta_v;
                  race.allocation = allocation;
                  const I x = p.footprint.offset + p.footprint.step * I(witness->first) + I(delta_u);
                  const I y = q.footprint.offset + q.footprint.step * I(witness->second) + I(delta_v);
                  const I begin = std::max(x, y), end = std::min(x + I(p.footprint.bytes), y + I(q.footprint.bytes));
                  race.region_offset = begin > 0 ? static_cast<std::uint64_t>(begin) : 0;
                  race.region_bytes = end > begin ? static_cast<std::uint64_t>(end - begin) : 0;
                  found = race;
                  return false;
                }
              return true;
            });
            if (found) return found;
          }
          return std::nullopt;
        };
        // Progressions with one step: each translation once, at the pair where the search below
        // first decides it, in the same order (the same first race).
        const auto &pu = progressions.at(a), &pv = progressions.at(b);
        if (pu && pv && (pu->step == 0 || pv->step == 0 || pu->step == pv->step)) {
          for (const auto &[p_u, p_v] :
               FirstPairs(du, *pu, dv, *pv, std::max(pu->step, pv->step), low, high, a.klass == b.klass)) {
            if (++unit_pairs > limits.unit_pairs) return cap("unit_pairs");
            const auto d = translation(p_u, p_v);
            if (!d) return unknown("delta_overflow:" + allocation);
            if (auto outcome = decide(p_u, p_v, *d)) return std::move(*outcome);
          }
          continue;
        }
        std::unordered_set<std::int64_t> memo; // d already decided disjoint (a meeting d returns)
        for (std::size_t p_u = 0; p_u < du.size(); ++p_u) {
          const auto [delta_u, i] = du[p_u];
          const I lo = I(delta_u) + low, hi = I(delta_u) + high;
          auto p_v = static_cast<std::size_t>(
              std::upper_bound(dv.begin(), dv.end(), lo, [](I x, const auto &e) { return x < I(e.first); }) - dv.begin());
          for (; p_v < dv.size() && I(dv[p_v].first) < hi; ++p_v) {
            const auto j = dv[p_v].second;
            if ((a.klass == b.klass && i == j) || (i == 0 && j == 0)) continue; // same unit; representative pair
            if (++unit_pairs > limits.unit_pairs) return cap("unit_pairs");
            const auto d = translation(p_u, p_v);
            if (!d) return unknown("delta_overflow:" + allocation);
            if (!memo.insert(*d).second) continue;
            if (auto outcome = decide(p_u, p_v, *d)) return std::move(*outcome);
          }
        }
      }
    }
  }

  // Lookup parts whose every lookup is a fixed table's element (table atoms, MemoryModel::lookupValue):
  // each part placed exactly in each unit of its class, by its unit's δ of the allocation and its
  // lookups' values at their arguments shifted by the unit's δ of their objects (one value per lookup
  // and unit), with the allocation's constant parts placed by δ. One sort of all placed spans per
  // allocation finds every pair whose spans meet; each such pair with a write and a lookup part:
  //  - in two units (not two representatives): decided exactly (ClassifyFamilyOverlap); an overlap is
  //    a race (units are never ordered);
  //  - in one member unit: the representative's own check decided the same pair at the
  //    representative's relative placement; at another relative placement any overlap is Unknown
  //    (this pass does not know the order inside a unit).
  // A containment member holds only the parts it performs some access of (CrossUnitPart::absent).
  // Cost: O(E log E + M) for E = sum over classes of units x parts on the allocation and M pairs of
  // meeting spans, plus one lookupValue per lookup and unit.
  std::set<std::string> exact_lookups;
  for (const auto &[allocation, lookup_classes] : lookups) {
    bool valued = true;
    // The classes whose representative checked its own pairs on the allocation with some lookup at
    // its exact value (the family checker values every lookup it can).
    std::vector<std::uint32_t> valued_classes;
    for (const auto &[klass, list] : lookup_classes) {
      bool some = false;
      for (const auto k : list)
        for (const auto &g : parts[k].footprint.gathers) {
          const bool known = model.lookupValue(g, g.arg).has_value();
          valued = valued && known;
          some = some || known;
        }
      if (some) valued_classes.push_back(klass);
    }
    if (!valued) {
      // Without this pass, a pair inside one member unit is left to the representative's own check
      // (the pass below skips it). That check carries over only to a member whose exact offsets are
      // the representative's moved by one δ per allocation (Class::valued_delta); a member admitted
      // on its form alone reads other table elements, so its own pairs are unchecked: Unknown.
      for (const auto klass : valued_classes) {
        const auto &c = quotient.classes.at(klass);
        for (std::size_t i = 1; i < c.units.size(); ++i)
          if (i >= c.valued_delta.size() || !c.valued_delta[i]) return unknown("member_lookup_pairs:" + allocation);
      }
      continue;
    }
    exact_lookups.insert(allocation);
    struct Placed {
      I lo, hi, shift;
      std::size_t part;
      std::uint32_t klass, index; // unit index in the class (0: the representative)
      bool lookup, write;
    };
    std::vector<Placed> placed;
    // (part, lookup, piece): a part on an allocation with a piecewise δ in its class is placed by its
    // piece's δ (two pieces of one member unit then sit at another relative placement than in the
    // representative, which the same-unit test below decides), any other by the allocation's δ.
    std::map<std::uint32_t, std::vector<std::tuple<std::size_t, bool, std::uint32_t>>> class_parts;
    for (const auto &[klass, list] : lookup_classes)
      for (const auto k : list) {
        const auto piece = lookup_pieces.find(k);
        class_parts[klass].emplace_back(k, true, piece == lookup_pieces.end() ? kWhole : piece->second);
      }
    if (const auto found = by_allocation.find(allocation); found != by_allocation.end())
      for (const auto &[group, entry] : found->second)
        for (const auto k : entry.all.parts) class_parts[group.klass].emplace_back(k, false, group.piece);
    std::map<std::size_t, I> representative_shift;
    for (const auto &[klass, list] : class_parts) {
      const auto &c = quotient.classes.at(klass);
      for (std::uint32_t i = 0; i < c.units.size(); ++i) {
        const auto delta_of = [&](const std::string &object) -> std::optional<I> {
          if (i == 0) return I(0);
          if (i >= c.delta.size()) return std::nullopt;
          const auto found = c.delta[i].find(object);
          if (found == c.delta[i].end()) return std::nullopt;
          return I(found->second);
        };
        const auto whole = delta_of(allocation);
        for (const auto &[k, lookup, piece] : list) {
          const auto &part = parts[k];
          // A containment member that performs none of the part's accesses holds no copy of it.
          if (i != 0 && std::binary_search(part.absent.begin(), part.absent.end(), i)) continue;
          std::optional<I> base = whole;
          if (piece != kWhole) base = i == 0 ? I(0) : I(c.pieces.at(allocation).delta.at(piece).at(i));
          if (!base) return unknown("delta_missing:" + allocation);
          I shift = *base;
          for (const auto &g : part.footprint.gathers) {
            const auto delta = delta_of(g.object);
            if (!delta) return unknown("delta_missing:" + g.object);
            const auto value = model.lookupValue(g, g.arg + *delta);
            if (!value) return unknown("lookup_value:" + allocation);
            I product, sum;
            if (__builtin_mul_overflow(g.coefficient, *value, &product) || __builtin_add_overflow(shift, product, &sum))
              return unknown("delta_overflow:" + allocation);
            shift = sum;
          }
          if (i == 0) representative_shift[k] = shift;
          const auto span = Span(part);
          placed.push_back({span.lo + shift, span.hi + shift, shift, k, klass, i, lookup, part.write});
          if (placed.size() > limits.refinements * 16) return cap("lookup_entries");
        }
      }
    }
    // The footprint of a placed part, ground (its lookups are in the shift).
    const auto ground = [&](const Placed &e) {
      auto footprint = parts[e.part].footprint;
      footprint.offset += e.shift;
      footprint.symbolic.clear();
      footprint.gathers.clear();
      return footprint;
    };
    // Each placed part as its members' bytes (AppendMemberBytes on its ground footprint), when they
    // fit kMemberIntervalBudget: two parts can overlap only where some of their member intervals meet,
    // so the sweep below pairs member intervals instead of the parts' spans (a sparse strided part's
    // span meets nearly every other part's) and decides each pair of placed parts once. Over the
    // budget, the parts' spans instead. O(E log E) for E member intervals.
    bool by_members = true;
    {
      std::vector<Placed> members;
      std::vector<Interval> bytes;
      for (std::size_t e = 0; by_members && e < placed.size(); ++e) {
        CrossUnitPart part = parts[placed[e].part];
        part.footprint = ground(placed[e]);
        bytes.clear();
        if (!AppendMemberBytes(part, kMemberIntervalBudget - members.size(), bytes)) by_members = false;
        else
          for (const auto &b : bytes) {
            auto entry = placed[e];
            entry.lo = b.lo;
            entry.hi = b.hi;
            members.push_back(entry);
          }
      }
      if (by_members) placed = std::move(members);
    }
    std::sort(placed.begin(), placed.end(), [](const Placed &x, const Placed &y) { return x.lo < y.lo; });
    // The pairs of placed parts decided so far (member intervals of one pair may meet several times).
    struct PairKey {
      std::size_t first_part, second_part;
      std::uint32_t first_klass, first_index, second_klass, second_index;
      bool operator==(const PairKey &) const = default;
    };
    struct PairHash {
      std::size_t operator()(const PairKey &k) const noexcept {
        std::size_t h = k.first_part * 0x9e3779b97f4a7c15ULL ^ k.second_part;
        h = h * 0x9e3779b97f4a7c15ULL ^ (std::size_t(k.first_klass) << 32 | k.first_index);
        return h * 0x9e3779b97f4a7c15ULL ^ (std::size_t(k.second_klass) << 32 | k.second_index);
      }
    };
    std::unordered_set<PairKey, PairHash> decided;
    std::uint64_t member_visits = 0;
    std::vector<std::size_t> active; // indexes into `placed` whose span may still meet a later one
    for (std::size_t j = 0; j < placed.size(); ++j) {
      const auto &f = placed[j];
      std::erase_if(active, [&](std::size_t a) { return placed[a].hi <= f.lo; });
      for (const auto a : active) {
        const auto &e = placed[a];
        // By members, unit_pairs counts pairs of placed parts (below, once per pair) as by spans; the
        // visits of meeting member intervals have their own bound.
        if (by_members ? ++member_visits > limits.unit_pairs * 16 : ++unit_pairs > limits.unit_pairs)
          return cap("unit_pairs");
        if ((!e.write && !f.write) || (!e.lookup && !f.lookup)) continue;
        const bool same_unit = e.klass == f.klass && e.index == f.index;
        if (same_unit && e.index == 0) continue;           // the representative's own pair
        if (!same_unit && e.index == 0 && f.index == 0) continue; // two representatives: the normal checker's
        if (same_unit && e.shift - f.shift == representative_shift.at(e.part) - representative_shift.at(f.part))
          continue; // the representative's pair at its own relative placement
        if (by_members) {
          const bool order = std::tie(e.part, e.klass, e.index) < std::tie(f.part, f.klass, f.index);
          const auto &x = order ? e : f, &y = order ? f : e;
          if (!decided.insert({x.part, y.part, x.klass, x.index, y.klass, y.index}).second) continue;
          if (++unit_pairs > limits.unit_pairs) return cap("unit_pairs");
        }
        if (++refinements > limits.refinements) return cap("refinements");
        const auto &w = e.write ? e : f, &o = e.write ? f : e;
        const auto &p = parts[w.part], &q = parts[o.part];
        const auto x = ground(w), y = ground(o);
        // A strided region (a TMA box) is exact only in the model (its spans are bounding intervals).
        if (!x.region_axes.empty() || !y.region_axes.empty()) {
          if (model.translatedFamilyOverlap(p.family, x, q.family, y).status == OverlapStatus::kDisjoint) continue;
          return unknown("lookup_region_overlap:" + allocation);
        }
        const auto relation = ClassifyFamilyOverlap(p.family, x, q.family, y);
        if (!relation.unknown.empty()) return unknown("lookup_overlap_unknown:" + allocation);
        if (relation.overlap.empty()) continue;
        if (same_unit) return unknown("member_lookup_overlap:" + allocation);
        for (const auto &r : relation.overlap)
          if (const auto witness = r.witness()) {
            CrossUnitOutcome race;
            race.status = Status::kRace;
            race.first_part = w.part;
            race.second_part = o.part;
            race.first_member = witness->first;
            race.second_member = witness->second;
            race.first_unit = quotient.classes.at(w.klass).units.at(w.index);
            race.second_unit = quotient.classes.at(o.klass).units.at(o.index);
            const auto delta_in = [&](const Placed &u) -> std::int64_t {
              if (u.index == 0) return 0;
              const auto &d = quotient.classes.at(u.klass).delta.at(u.index);
              const auto found = d.find(allocation);
              return found == d.end() ? 0 : found->second;
            };
            race.first_delta = delta_in(w);
            race.second_delta = delta_in(o);
            race.allocation = allocation;
            const I xa = x.offset + x.step * I(witness->first), ya = y.offset + y.step * I(witness->second);
            const I begin = std::max(xa, ya), end = std::min(xa + I(x.bytes), ya + I(y.bytes));
            race.region_offset = begin > 0 ? static_cast<std::uint64_t>(begin) : 0;
            race.region_bytes = end > begin ? static_cast<std::uint64_t>(end - begin) : 0;
            return race;
          }
        return unknown("lookup_overlap_unknown:" + allocation);
      }
      active.push_back(j);
    }
  }

  // Lookup parts: every pair with at least one lookup part, over pairs of unit groups. The parts of a
  // class are bucketed by their lookup terms (constant parts: the bucket without terms). Two buckets
  // whose translated terms are equal cancel them: their residual spans are compared exactly, as in
  // the constant pass. Other bucket pairs are decided once on their residual hulls, then pair by pair.
  for (const auto &[allocation, lookup_classes] : lookups) {
    if (exact_lookups.contains(allocation)) continue;
    for (const auto &[klass, list] : lookup_classes)
      for (const auto k : list)
        if (lookup_pieces.contains(k)) return unknown("piecewise_lookup:" + allocation);
    struct Group {
      std::vector<std::int64_t> delta; // over On::objects
      std::vector<std::uint32_t> units; // indexes into the class's units
    };
    struct Bucket {
      bool lookup = false;
      std::vector<GatherTerm> terms; // sorted by (symbol, arg)
      PartIndex all;                 // residual spans (the footprint without its lookups)
      std::vector<std::size_t> writes;
      Interval write_hull{0, 0}, all_hull{0, 0};
      // The hulls widened by the range of the lookups' sum (MemoryModel::lookupRange), when every
      // lookup has one: the bytes the bucket's writes / parts can touch for every valuation.
      bool bounded = false;
      Interval write_range{0, 0}, all_range{0, 0};
    };
    struct On {
      std::vector<Bucket> buckets;
      std::vector<std::string> objects; // the allocation, then the lookups' objects
      std::vector<Group> groups;
      std::string alias;
      bool write = false, uniform = true;
    };
    std::map<std::uint32_t, On> on;
    for (const auto &[klass, list] : lookup_classes) {
      auto &entry = on[klass];
      std::map<std::vector<std::tuple<std::string, I, I>>, std::size_t> index;
      for (const auto k : list) {
        auto terms = parts[k].footprint.gathers;
        std::sort(terms.begin(), terms.end(), [](const GatherTerm &x, const GatherTerm &y) {
          return std::tie(x.symbol, x.arg) < std::tie(y.symbol, y.arg);
        });
        std::vector<std::tuple<std::string, I, I>> key;
        for (const auto &t : terms) key.emplace_back(t.symbol, t.arg, t.coefficient);
        const auto [it, added] = index.try_emplace(std::move(key), entry.buckets.size());
        if (added) entry.buckets.push_back({true, std::move(terms), {}, {}, {0, 0}, {0, 0}});
        auto &bucket = entry.buckets[it->second];
        bucket.all.parts.push_back(k);
      }
    }
    if (const auto found = by_allocation.find(allocation); found != by_allocation.end())
      for (const auto &[group, entry] : found->second) {
        Bucket bucket;
        bucket.all.parts = entry.all.parts;
        on[group.klass].buckets.push_back(std::move(bucket));
      }
    for (auto &[klass, entry] : on) {
      entry.objects.push_back(allocation);
      for (auto &bucket : entry.buckets) {
        for (const auto k : bucket.all.parts) {
          bucket.all.spans.push_back(Span(parts[k]));
          if (parts[k].write) bucket.writes.push_back(k);
          if (entry.alias.empty()) entry.alias = parts[k].footprint.alias;
        }
        bucket.all.Build();
        const auto hull = [&](const auto &list) {
          Interval h{0, 0};
          bool first = true;
          for (const auto k : list) {
            const auto span = Span(parts[k]);
            h = first ? span : Interval{std::min(h.lo, span.lo), std::max(h.hi, span.hi)};
            first = false;
          }
          return h;
        };
        bucket.write_hull = hull(bucket.writes);
        bucket.all_hull = hull(bucket.all.parts);
        entry.write |= !bucket.writes.empty();
        for (const auto &g : bucket.terms) {
          entry.uniform &= g.uniform;
          if (std::find(entry.objects.begin(), entry.objects.end(), g.object) == entry.objects.end())
            entry.objects.push_back(g.object);
        }
      }
      const auto &c = quotient.classes.at(klass);
      std::map<std::vector<std::int64_t>, std::size_t> index;
      for (std::uint32_t i = 0; i < c.units.size(); ++i) {
        std::vector<std::int64_t> delta(entry.objects.size(), 0);
        if (i > 0) {
          if (i >= c.delta.size()) return unknown("delta_missing:" + allocation);
          for (std::size_t o = 0; o < entry.objects.size(); ++o) {
            const auto found = c.delta[i].find(entry.objects[o]);
            if (found == c.delta[i].end()) return unknown("delta_missing:" + entry.objects[o]);
            delta[o] = found->second;
          }
        }
        const auto [it, added] = index.try_emplace(delta, entry.groups.size());
        if (added) entry.groups.push_back({std::move(delta), {}});
        entry.groups[it->second].units.push_back(i);
      }
    }
    // Each bucket's value-range hulls. A query of two buckets holds at most twice the most lookups
    // of one bucket. O(buckets x lookups).
    std::size_t most_terms = 0;
    for (const auto &[klass, entry] : on)
      for (const auto &bucket : entry.buckets) most_terms = std::max(most_terms, bucket.terms.size());
    for (auto &[klass, entry] : on)
      for (auto &bucket : entry.buckets) {
        I lo = 0, hi = 0;
        bool bounded = true;
        for (const auto &g : bucket.terms) {
          const auto range = model.lookupRange(g, 2 * most_terms);
          I x, y;
          if (!range || __builtin_mul_overflow(g.coefficient, range->first, &x) ||
              __builtin_mul_overflow(g.coefficient, range->second, &y) ||
              __builtin_add_overflow(lo, std::min(x, y), &lo) || __builtin_add_overflow(hi, std::max(x, y), &hi)) {
            bounded = false;
            break;
          }
        }
        const auto widen = [&](const Interval &hull, Interval &out) {
          return !__builtin_add_overflow(hull.lo, lo, &out.lo) && !__builtin_add_overflow(hull.hi, hi, &out.hi);
        };
        bucket.bounded = bounded && widen(bucket.write_hull, bucket.write_range) && widen(bucket.all_hull, bucket.all_range);
      }
    // Lookup terms translated to a unit with δ `delta` over `objects`.
    const auto shift_terms = [](std::vector<GatherTerm> terms, const std::vector<std::string> &objects,
                                const std::vector<std::int64_t> &delta) {
      for (auto &g : terms) g.arg += I(delta[std::find(objects.begin(), objects.end(), g.object) - objects.begin()]);
      return terms;
    };
    const auto same_terms = [](const std::vector<GatherTerm> &x, const std::vector<GatherTerm> &y) {
      return std::equal(x.begin(), x.end(), y.begin(), y.end(), [](const GatherTerm &a, const GatherTerm &b) {
        return a.symbol == b.symbol && a.arg == b.arg && a.coefficient == b.coefficient;
      });
    };
    MemoryAccessFamily single;
    single.count = 1;
    // One region covering `hull` of a bucket placed in a unit: its translated terms over [lo, hi).
    const auto region = [&](const On &side, const Bucket &bucket, const Group &group,
                            const Interval &hull) -> std::optional<FamilyFootprint> {
      const I width = hull.hi - hull.lo;
      if (width <= 0 || width > I(UINT64_MAX)) return std::nullopt;
      FamilyFootprint f;
      f.space = "global";
      f.allocation = allocation;
      f.alias = side.alias;
      f.offset = hull.lo + I(group.delta.front());
      f.bytes = static_cast<std::uint64_t>(width);
      f.affine = true;
      f.gathers = shift_terms(bucket.terms, side.objects, group.delta);
      if (bucket.lookup) f.symbolic = "lookups";
      return f;
    };
    const auto placed = [&](const CrossUnitPart &part, const On &side, const Group &group) {
      auto footprint = part.footprint;
      footprint.offset += I(group.delta.front());
      footprint.gathers = shift_terms(footprint.gathers, side.objects, group.delta);
      return footprint;
    };
    for (const auto &[a, A] : on) {
      if (!A.write) continue;
      for (const auto &[b, B] : on) {
        if (!shared_class(a) && !shared_class(b)) continue;
        // Objects both classes look up, with the relative shifts that make some pair of their
        // lookups coincide (arg_p + δ_u = arg_q + δ_v); the key holds any other shift as "apart".
        std::vector<std::pair<std::size_t, std::size_t>> common; // (index in A.objects, in B.objects)
        for (std::size_t x = 1; x < A.objects.size(); ++x)
          if (const auto y = std::find(B.objects.begin() + 1, B.objects.end(), A.objects[x]); y != B.objects.end())
            common.emplace_back(x, static_cast<std::size_t>(y - B.objects.begin()));
        std::vector<std::set<std::int64_t>> meets(common.size());
        for (std::size_t c = 0; c < common.size(); ++c) {
          const auto &object = A.objects[common[c].first];
          for (const auto &P : A.buckets)
            for (const auto &x : P.terms)
              if (x.object == object)
                for (const auto &Q : B.buckets)
                  for (const auto &y : Q.terms)
                    if (y.symbol == x.symbol) meets[c].insert(std::int64_t(x.arg - y.arg));
        }
        const bool relative = A.uniform && B.uniform;
        // The buckets of B a write bucket of A placed d bytes below them can meet: a bounded pair
        // whose value-range hulls are apart is disjoint for every valuation (the hulls cover every
        // byte their parts touch), the same Disjoint the region test below decides, so it is never
        // enumerated. Sorted, in the enumeration order of B's buckets. O(log |B| + matches) per
        // write bucket instead of |B| region tests.
        PartIndex reach;
        std::vector<std::size_t> unbounded;
        for (std::size_t k = 0; k < B.buckets.size(); ++k)
          if (B.buckets[k].bounded) {
            reach.parts.push_back(k);
            reach.spans.push_back(B.buckets[k].all_range);
          } else unbounded.push_back(k);
        reach.Build();
        const auto meeting = [&](const Bucket &P, std::int64_t d) {
          std::vector<std::size_t> found;
          if (!P.bounded) {
            found.resize(B.buckets.size());
            for (std::size_t k = 0; k < found.size(); ++k) found[k] = k;
            return found;
          }
          found = unbounded;
          reach.Query(P.write_range.lo - I(d), P.write_range.hi - I(d), [&](std::size_t index) {
            found.push_back(reach.parts[index]);
            return true;
          });
          std::sort(found.begin(), found.end());
          return found;
        };
        std::set<std::vector<std::int64_t>> memo;
        for (std::size_t g = 0; g < A.groups.size(); ++g)
          for (std::size_t h = 0; h < B.groups.size(); ++h) {
            const auto &G = A.groups[g], &H = B.groups[h];
            // Unit pairs realized by the group pair, without same-unit and representative pairs.
            const std::uint64_t pairs = std::uint64_t(G.units.size()) * H.units.size();
            const bool zero = G.units.front() == 0 && H.units.front() == 0;
            const std::uint64_t excluded = a == b ? (g == h ? G.units.size() : 0) : (zero ? 1 : 0);
            if (pairs == excluded) continue;
            if (++unit_pairs > limits.unit_pairs) return cap("unit_pairs");
            std::int64_t d;
            if (__builtin_sub_overflow(H.delta.front(), G.delta.front(), &d)) return unknown("delta_overflow:" + allocation);
            std::vector<std::int64_t> key;
            if (relative) {
              key.push_back(d);
              for (std::size_t c = 0; c < common.size(); ++c) {
                std::int64_t t;
                if (__builtin_sub_overflow(H.delta[common[c].second], G.delta[common[c].first], &t))
                  return unknown("delta_overflow:" + allocation);
                const bool meet = meets[c].contains(t);
                key.push_back(meet);
                key.push_back(meet ? t : 0);
              }
            } else {
              key = {std::int64_t(g), std::int64_t(h)};
            }
            if (!memo.insert(std::move(key)).second) continue;
            for (const auto &P : A.buckets) {
              if (P.writes.empty()) continue;
              const auto x_terms = shift_terms(P.terms, A.objects, G.delta);
              for (const auto q_index : meeting(P, d)) {
                const auto &Q = B.buckets[q_index];
                if (!P.lookup && !Q.lookup) continue; // the constant pass
                if (P.lookup && Q.lookup && same_terms(x_terms, shift_terms(Q.terms, B.objects, H.delta))) {
                  // Equal lookups cancel: residual spans, exactly.
                  for (const auto k : P.writes) {
                    const auto &p = parts[k];
                    const auto span = Span(p);
                    auto x = p.footprint;
                    x.symbolic.clear();
                    x.gathers.clear();
                    std::optional<CrossUnitOutcome> found;
                    Q.all.Query(span.lo - I(d), span.hi - I(d), [&](std::size_t index) {
                      const auto &q = parts[Q.all.parts[index]];
                      if (++refinements > limits.refinements) {
                        found = cap("refinements");
                        return false;
                      }
                      auto y = q.footprint;
                      y.symbolic.clear();
                      y.gathers.clear();
                      y.offset += I(d);
                      const auto relation = ClassifyFamilyOverlap(p.family, x, q.family, y);
                      if (!relation.overlap.empty() || !relation.unknown.empty()) {
                        found = unknown("symbolic_overlap:" + allocation);
                        return false;
                      }
                      return true;
                    });
                    if (found) return std::move(*found);
                  }
                  continue;
                }
                const auto x = region(A, P, G, P.write_hull), y = region(B, Q, H, Q.all_hull);
                if (x && y && model.translatedFamilyOverlap(single, *x, single, *y).status == OverlapStatus::kDisjoint)
                  continue;
                // The hulls may meet: part by part.
                for (const auto k : P.writes) {
                  const auto &p = parts[k];
                  const auto px = placed(p, A, G);
                  for (const auto l : Q.all.parts) {
                    const auto &q = parts[l];
                    if (++decisions > limits.symbolic_decisions) return cap("symbolic_decisions");
                    if (model.translatedFamilyOverlap(p.family, px, q.family, placed(q, B, H)).status !=
                        OverlapStatus::kDisjoint)
                      return unknown("symbolic_overlap:" + allocation);
                  }
                }
              }
            }
          }
      }
    }
  }
  return {};
}

// Atomic parts (CrossUnitPart::family.first.atomic_scope: global atom/red and bulk reductions that class
// mode admits as order-free reductions, unit_classes.cpp PreconditionScan): two atomic writes of
// different units are no race (PTX: atomic operations of one width on the same naturally aligned
// element are morally strong; the admitted sites all have one element width, so two of them update the
// same element or disjoint bytes). An atomic write and an ordinary access of different units are a
// race, as two ordinary accesses with a write are. The pass knows only write and non-write parts, so
// it runs twice, exactly:
// 1. on the ordinary parts alone (the ordinary pairs);
// 2. on the atomic parts as non-write parts together with, as write parts, the ordinary parts that may
//    share their storage (the same space and allocation, an alias scope, or no placement): every pair
//    there with a write has an ordinary part, and a pair with an atomic part is an atomic-ordinary
//    pair. Two atomic parts are never paired (neither writes). A race between two ordinary parts in
//    this pass can only be two reads made writes (pass 1 found no ordinary race): it is Unknown
//    (cross_unit_unknown, a per-unit restart), never a race and never skipped.
// Without atomic parts only pass 1 runs, on all parts. Cost: the two passes' costs over
// disjoint (pass 1) and overlapping (pass 2: atomic parts plus the ordinary parts on their storage)
// part sets; the parts are copied once each, O(parts).
CrossUnitOutcome CheckCrossUnit(std::span<const CrossUnitPart> parts, const UnitQuotient &quotient,
                                MemoryModel &model, const CrossUnitLimits &limits) {
  const auto atomic = [](const CrossUnitPart &part) { return part.write && part.family.first.atomic_scope.has_value(); };
  if (std::none_of(parts.begin(), parts.end(), atomic)) return CheckCrossUnitPass(parts, quotient, model, limits);
  const auto remap = [](CrossUnitOutcome outcome, const std::vector<std::size_t> &index) {
    if (outcome.status == Status::kRace) {
      outcome.first_part = index.at(outcome.first_part);
      outcome.second_part = index.at(outcome.second_part);
    }
    return outcome;
  };
  std::vector<CrossUnitPart> subset;
  std::vector<std::size_t> index;
  for (std::size_t k = 0; k < parts.size(); ++k)
    if (!atomic(parts[k])) {
      subset.push_back(parts[k]);
      index.push_back(k);
    }
  if (auto first = CheckCrossUnitPass(subset, quotient, model, limits); first.status != Status::kNone)
    return remap(std::move(first), index);
  std::set<std::pair<std::string, std::string>> storage;
  for (const auto &part : parts)
    if (atomic(part)) storage.insert({part.footprint.space, part.footprint.allocation});
  subset.clear();
  index.clear();
  std::vector<bool> ordinary;
  for (std::size_t k = 0; k < parts.size(); ++k) {
    const auto &part = parts[k];
    const bool is_atomic = atomic(part);
    const bool shares = !KnownSpace(part.footprint.space) || part.footprint.empty || !part.footprint.alias.empty() ||
                        storage.contains({part.footprint.space, part.footprint.allocation});
    if (!is_atomic && !shares) continue;
    auto copy = part;
    copy.write = !is_atomic;
    subset.push_back(std::move(copy));
    index.push_back(k);
    ordinary.push_back(!is_atomic);
  }
  auto second = CheckCrossUnitPass(subset, quotient, model, limits);
  if (second.status == Status::kRace && ordinary.at(second.first_part) && ordinary.at(second.second_part)) {
    CrossUnitOutcome unknown;
    unknown.status = Status::kUnknown;
    unknown.reason = "atomic_storage_ordinary_pair";
    return unknown;
  }
  return remap(std::move(second), index);
}
} // namespace sentryward::algorithm
