#pragma once
#include <algorithm>
#include <cstddef>
#include <utility>

namespace sentryward::algorithm {

// Empty a node-based hash table (std::unordered_map / std::unordered_set) that is reused once per
// query. clear() keeps the bucket array and zero-fills all of it, so a table that once grew large
// costs that whole array on every later clear even when it holds a few entries; when the bucket
// array is much larger than the entries, the table is replaced by a fresh one instead (its old
// buckets freed once). Either way the table is empty afterwards with the same hasher and equality:
// lookups and insertions behave exactly as after clear(). O(entries + min(buckets, 4 * entries + 64)).
template <class Table> void ResetTable(Table& table) {
  if (table.bucket_count() > 4 * table.size() + 64) {
    Table fresh(0, table.hash_function(), table.key_eq());
    table.swap(fresh);
  } else {
    table.clear();
  }
}

}  // namespace sentryward::algorithm

#include <cstdint>
#include <vector>

namespace sentryward::algorithm {

// A visited set over dense integer IDs (graph or arena node numbers) for one traversal: a stamp per
// ID instead of a hash-set node per visited ID. Leases come from a per-thread pool, so nested or
// consecutive traversals each have their own set and none allocates per visit; a new lease (or
// clear()) empties the set in O(1) by a new stamp. Membership is exactly that of a fresh
// std::unordered_set of the same insertions. O(1) per insert and lookup; the stamp array grows to
// the largest ID inserted.
class VisitedIds {
 public:
  VisitedIds() {
    auto& pool = Pool();
    if (pool.empty()) table_ = new Table;
    else { table_ = pool.back(); pool.pop_back(); }
    clear();
  }
  ~VisitedIds() { Pool().push_back(table_); }
  VisitedIds(const VisitedIds&) = delete;
  VisitedIds& operator=(const VisitedIds&) = delete;
  void clear() {
    if (++table_->stamp == 0) {
      std::fill(table_->stamps.begin(), table_->stamps.end(), 0u);
      table_->stamp = 1;
    }
  }
  // Inserts id; returns whether it was absent (std::unordered_set::insert(id).second).
  bool insert(std::size_t id) {
    auto& t = *table_;
    if (id >= t.stamps.size()) t.stamps.resize(std::max<std::size_t>(id + 1, 2 * t.stamps.size()), 0u);
    if (t.stamps[id] == t.stamp) return false;
    t.stamps[id] = t.stamp;
    return true;
  }
  bool contains(std::size_t id) const {
    const auto& t = *table_;
    return id < t.stamps.size() && t.stamps[id] == t.stamp;
  }

 private:
  struct Table { std::vector<std::uint32_t> stamps; std::uint32_t stamp = 0; };
  struct Tables { std::vector<Table*> free; ~Tables() { for (auto* t : free) delete t; } };
  static std::vector<Table*>& Pool() { thread_local Tables tables; return tables.free; }
  Table* table_;
};

}  // namespace sentryward::algorithm
