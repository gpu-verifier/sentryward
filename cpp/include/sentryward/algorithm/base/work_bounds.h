#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <source_location>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sentryward::work_bounds {
// The analysis work bounds. A bound only schedules the search; it never decides a result. A run
// ends in a verdict, a timeout or a memory limit. Every bound is one of three kinds:
//
// Terminal bounds (Bound): a bound whose exhaustion would end the analysis with a refusal (budget
// exceeded, a lifting refusal, unsupported because of work). They are lifted: Bound returns
// kLifted, so only the run's time and memory limits stop that work. A value that also paces work
// (when a collection runs, which representation a lowering picks) keeps that role at its own call
// site.
//
// Route bounds (RouteBound): bounds inside one proof route of the equivalence checker. Hitting one
// ends that route only; the checker goes on with its next route, and a family that no route proves
// is not proven. Each exhaustion site records the hit (Hit). The comparison runs in rounds
// (rg::compare): round 1 at the fixed values (scale 1); a family left unproved in a round that hit
// a route bound before the family finished is compared again in the next round with every route
// bound multiplied by RouteRound's scale (the comparison's factor, 4, per round: 4, 16, ...),
// until it is proved, until a round reaches it with no hit (its not-proven is then the result at
// any larger bound), or until the time or memory limit. A proof is a proof under any bound, so a
// round never loses one.
//
// Depth guards of the checker's recursions (DepthBound): recursion depth over the expression DAG,
// bounded for the call stack. They escalate as route bounds up to StackFactor() times their fixed
// value (the analysis thread's stack is that many times the 8 MiB main-thread stack the fixed
// values are sized for, AnalysisStackBytes). Beyond that a hit is a stack limit (StackHit): the
// comparison then ends with the memory-limit status "call_stack_limit", never a verdict.
//
// Not bounds in this sense: representation thresholds (what a form looks like, when a collection
// runs), cache capacities, report samples, and rule-scope limits that define the shape a rule
// recognizes.

// 2^50: beyond any count a run reaches within its time limit, and far enough below the 64-bit
// maximum that the small sums and products the call sites form (bound + k, bound * k, k < 2^13)
// cannot overflow.
inline constexpr std::uint64_t kLifted = std::uint64_t(1) << 50;
template <class T> constexpr T LiftedValue() {
  static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>);
  constexpr auto cap = static_cast<std::uint64_t>(std::numeric_limits<T>::max()) / 16;
  return static_cast<T>(std::min<std::uint64_t>(kLifted, cap));
}
// A terminal bound: always kLifted (for a narrower type: a sixteenth of its maximum). The argument,
// the call site's fixed stop, is not applied.
template <class T> constexpr T Bound(T) { return LiftedValue<T>(); }

// The comparison round's factor on every route bound: 1 in round 1 and outside comparisons.
inline std::atomic<std::uint64_t> &ScaleCell() {
  static std::atomic<std::uint64_t> scale{1};
  return scale;
}
inline std::uint64_t RouteScale() { return ScaleCell().load(std::memory_order_relaxed); }
// fixed * scale, saturating at LiftedValue<T>. O(1).
template <class T> T Scaled(T fixed, std::uint64_t scale) {
  static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>);
  const std::uint64_t cap = LiftedValue<T>();
  if (fixed <= T(0) || scale <= 1) return fixed;
  const auto value = static_cast<std::uint64_t>(fixed);
  if (value >= cap || scale >= cap / value) return static_cast<T>(std::max(cap, value));
  return static_cast<T>(value * scale);
}
// A route bound at the current round's scale.
template <class T> T RouteBound(T fixed) { return Scaled(fixed, RouteScale()); }

// Hits of route bounds: a route stopped by one of them. One relaxed increment per stop, O(1);
// read by the comparison's rounds.
inline std::atomic<std::uint64_t> &HitCell() {
  static std::atomic<std::uint64_t> hits{0};
  return hits;
}
// Hits per call site (file basename:line), for the comparison's round records (which bounds a
// round hit). A hit adds to the count of its site's (kind, file name, line) key under a mutex: the
// file name and kind are the compiler's string literals (a source_location's file_name() is fixed
// per call site), so no string is built per hit; SiteSnapshot builds the "kind + basename:line"
// strings and adds up keys whose strings are equal (one file named by different literals in two
// translation units). The snapshot is the same map as one string-keyed update per hit gives.
// O(1) expected per hit; O(sites log sites) per snapshot (a round record, at most every 2 s).
struct SiteKey {
  const char *kind;
  const char *file;
  std::uint_least32_t line;
  bool operator==(const SiteKey &) const = default;
};
struct SiteKeyHash {
  std::size_t operator()(const SiteKey &k) const {
    const std::size_t h = std::hash<const void *>()(k.file) * 0x9E3779B97F4A7C15ull;
    return h ^ (std::hash<const void *>()(k.kind) + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2)) ^ k.line;
  }
};
struct SiteHits {
  std::mutex mutex;
  std::unordered_map<SiteKey, std::uint64_t, SiteKeyHash> counts;
};
inline SiteHits &SiteCell() {
  static SiteHits sites;
  return sites;
}
inline void RecordSite(const std::source_location &site, const char *kind, std::uint64_t count = 1) {
  if (!count) return;
  auto &sites = SiteCell();
  std::lock_guard lock(sites.mutex);
  sites.counts[SiteKey{kind, site.file_name(), site.line()}] += count;
}
inline std::map<std::string, std::uint64_t> SiteSnapshot() {
  std::vector<std::pair<SiteKey, std::uint64_t>> entries;
  {
    auto &sites = SiteCell();
    std::lock_guard lock(sites.mutex);
    entries.assign(sites.counts.begin(), sites.counts.end());
  }
  std::map<std::string, std::uint64_t> out;
  for (const auto &[key, count] : entries) {
    std::string file = key.file;
    if (const auto slash = file.find_last_of('/'); slash != std::string::npos) file.erase(0, slash + 1);
    out[std::string(key.kind) + file + ":" + std::to_string(key.line)] += count;
  }
  return out;
}
inline void Hit(const std::source_location site = std::source_location::current()) {
  HitCell().fetch_add(1, std::memory_order_relaxed);
  RecordSite(site, "");
}
// `count` hits at one site at once (a loop that would record one hit per remaining step): the same
// totals and per-site counts as `count` calls of Hit(site). O(1).
inline void Hit(std::uint64_t count, const std::source_location site = std::source_location::current()) {
  if (!count) return;
  HitCell().fetch_add(count, std::memory_order_relaxed);
  RecordSite(site, "", count);
}
inline std::uint64_t Hits() { return HitCell().load(std::memory_order_relaxed); }
// `count > RouteBound(fixed)`, recording a hit when true.
template <class A, class B> bool Over(A count, B fixed, const std::source_location site = std::source_location::current()) {
  if (count > RouteBound(fixed)) { Hit(site); return true; }
  return false;
}
// `count >= RouteBound(fixed)`, recording a hit when true.
template <class A, class B> bool AtLeast(A count, B fixed, const std::source_location site = std::source_location::current()) {
  if (count >= RouteBound(fixed)) { Hit(site); return true; }
  return false;
}

// The analysis thread's stack (run.cpp) and its factor over the 8 MiB the fixed depth guards are
// sized for. Reserved address space: only the pages a recursion touches become resident. The factor
// is 1 until the executable runs the analysis on that thread (SetStackFactor), so code on an
// ordinary thread keeps the fixed guards.
inline constexpr std::size_t kMainStackBytes = std::size_t(8) << 20;
inline constexpr std::uint64_t kAnalysisStackFactor = 128;
inline std::atomic<std::uint64_t> &StackFactorCell() {
  static std::atomic<std::uint64_t> factor{1};
  return factor;
}
inline std::uint64_t StackFactor() { return StackFactorCell().load(std::memory_order_relaxed); }
inline void SetStackFactor(std::uint64_t factor) { StackFactorCell().store(std::max<std::uint64_t>(factor, 1)); }
inline std::size_t AnalysisStackBytes() { return kMainStackBytes * StackFactor(); }
// Hits of a depth guard at its stack cap (StackFactor() times its fixed value).
inline std::atomic<std::uint64_t> &StackHitCell() {
  static std::atomic<std::uint64_t> hits{0};
  return hits;
}
inline void StackHit(const std::source_location site = std::source_location::current()) {
  StackHitCell().fetch_add(1, std::memory_order_relaxed);
  RecordSite(site, "stack:");
}
inline std::uint64_t StackHits() { return StackHitCell().load(std::memory_order_relaxed); }
// A depth guard at the current round's scale, at most StackFactor() times its fixed value.
template <class T> T DepthBound(T fixed) { return Scaled(fixed, std::min(RouteScale(), StackFactor())); }
// A depth guard (at DepthBound) was hit: a route hit below the stack cap, a stack hit at it.
inline void DepthHit(const std::source_location site = std::source_location::current()) {
  if (RouteScale() < StackFactor()) Hit(site); else StackHit(site);
}
// `depth > DepthBound(fixed)`, recording the hit when true.
template <class A, class B> bool DeeperThan(A depth, B fixed, const std::source_location site = std::source_location::current()) {
  if (depth <= DepthBound(fixed)) return false;
  DepthHit(site);
  return true;
}

// The scale of one comparison round while it lives (rg::compare). The comparison runs on one thread.
class RouteRound {
 public:
  explicit RouteRound(std::uint64_t scale) : previous_(RouteScale()) {
    ScaleCell().store(std::max<std::uint64_t>(scale, 1), std::memory_order_relaxed);
  }
  ~RouteRound() { ScaleCell().store(previous_, std::memory_order_relaxed); }
  RouteRound(const RouteRound &) = delete;
  RouteRound &operator=(const RouteRound &) = delete;

 private:
  std::uint64_t previous_;
};
} // namespace sentryward::work_bounds
