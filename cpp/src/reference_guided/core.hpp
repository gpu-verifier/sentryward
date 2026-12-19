#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include "rational.hpp"
#include "sentryward/equivalence/ieee_bits.h"
#include "sentryward/algorithm/base/work_bounds.h"
#include <chrono>
#include <climits>
#include <cmath>
#include <compare>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "sentryward/reference_guided/base.h"
namespace rg {
using Q = Rational; // Z and Rational come from rational.hpp
// One-limb operands take one hardware divide or gcd; each result equals the
// cpp_int formula below it.
inline Z floorz(const Z &n, const Z &d) {
  rational_detail::Limb a, b;
  bool na, nb;
  if (rational_detail::limb(n, a, na) && rational_detail::limb(d, b, nb) && b != 0) {
    // Truncated quotient, minus one when the truncated remainder (sign of n) is negative.
    const rational_detail::SignedWide q(a / b), v = (na != nb ? -q : q) - (na && a % b != 0);
    return rational_detail::make(rational_detail::Wide(v < 0 ? -v : v), v < 0);
  }
  Z q = n / d, r = n % d;
  if (r < 0)
    --q;
  return q;
}
inline Z modz(const Z &n, const Z &d) {
  rational_detail::Limb a, b;
  bool na, nb;
  if (rational_detail::limb(n, a, na) && rational_detail::limb(d, b, nb) && !nb && b != 0) {
    // d > 0: n - floorz(n, d)*d is the truncated remainder, plus d when it is negative.
    const rational_detail::Limb r = a % b;
    return Z((na && r != 0) ? rational_detail::Limb(b - r) : r);
  }
  return n - floorz(n, d) * d;
}
inline Z floorq(const Q &q) { return floorz(q.numerator(), q.denominator()); }
inline Z pow2(unsigned w) {
  return w < rational_detail::limb_bits ? Z(rational_detail::Limb(1) << w) : Z(Z(1) << w);
}
// 2^k for an integer k of either sign.
inline Q pow2_signed(long k) { return k >= 0 ? Q(pow2(unsigned(k))) : Q(Z(1), pow2(unsigned(-k))); }
// The binade of a positive rational m: the e with 2^e <= m < 2^(e + 1). O(digits).
inline long binade(const Q &m) {
  long e = long(boost::multiprecision::msb(m.numerator())) - long(boost::multiprecision::msb(m.denominator()));
  if (m < pow2_signed(e)) --e;
  return e;
}
// The spacing at the positive rational m of a binary grid of `precision` significant bits with smallest normal
// exponent `emin`: 2^(e + 1 - precision) at binade e >= emin, the subnormal spacing below. O(digits).
inline Q grid_spacing(const Q &m, unsigned precision, long emin) {
  return pow2_signed(std::max(binade(m), emin) + 1 - long(precision));
}
// A nonnegative magnitude rounded to that grid in the IEEE direction `mode` of a value of sign `negative`: 'n'
// nearest-even, 'a' nearest ties away, 'z' toward zero, 'm' toward -inf, 'p' toward +inf (the directions of 'm'
// and 'p' depend on the sign). Exact rational arithmetic. O(digits).
inline Q round_magnitude_to_grid(const Q &magnitude, unsigned precision, long emin, char mode, bool negative) {
  if (magnitude == 0) return Q(0);
  const Q spacing = grid_spacing(magnitude, precision, emin);
  const Q steps = magnitude / spacing;
  Z whole = floorq(steps);
  const Q fraction = steps - Q(whole);
  bool up = false;
  if (fraction != 0) switch (mode) {
    case 'n': up = fraction > Q(1, 2) || (fraction == Q(1, 2) && (whole & 1) != 0); break;
    case 'a': up = fraction >= Q(1, 2); break;
    case 'z': up = false; break;
    case 'm': up = negative; break;
    case 'p': up = !negative; break;
  }
  if (up) whole += 1;
  return Q(whole) * spacing;
}
// A binary floating-point storage format: bit width, significand precision (the hidden bit included), and the
// smallest normal and largest finite exponents.
struct FloatFormat { unsigned width, precision; long emin, emax; };
// The formats f16, bf16, f32, f64, e4m3 (no infinity) and e5m2 by type name; nothing for other names.
inline std::optional<FloatFormat> float_format(std::string_view t) {
  if (t == "f16") return FloatFormat{16, 11, -14, 15};
  if (t == "bf16") return FloatFormat{16, 8, -126, 127};
  if (t == "f32") return FloatFormat{32, 24, -126, 127};
  if (t == "f64") return FloatFormat{64, 53, -1022, 1023};
  if (t == "e4m3") return FloatFormat{8, 4, -6, 8};
  if (t == "e5m2") return FloatFormat{8, 3, -14, 15};
  return std::nullopt;
}
// The largest finite magnitude (2^p - 1) 2^(emax + 1 - p); 448 for e4m3, whose S.1111.111 is NaN.
inline Q largest_finite(const FloatFormat &f) {
  if (f.width == 8 && f.precision == 4) return Q(448);
  return Q(Z((pow2(f.precision) - 1) * pow2(unsigned(f.emax + 1 - long(f.precision)))));
}
// k with 2^-k the least positive (subnormal) value: precision - 1 - emin.
inline unsigned least_subnormal_exponent(const FloatFormat &f) { return unsigned(long(f.precision) - 1 - f.emin); }
// gcd(|x|, |y|) with a one-limb fast path.
inline Z gcdz(const Z &x, const Z &y) {
  rational_detail::Limb a, b;
  if (rational_detail::limb(x, a) && rational_detail::limb(y, b))
    return Z(rational_detail::Limb(std::gcd(a, b)));
  return boost::multiprecision::gcd(boost::multiprecision::abs(x), boost::multiprecision::abs(y));
}
inline std::string str(const Q &q) {
  return q.numerator().str() +
         (q.denominator() == 1 ? "" : "/" + q.denominator().str());
}
inline void mix(size_t &h, size_t v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}
inline size_t hashq(const Q &q) {
  size_t h = boost::multiprecision::hash_value(q.numerator());
  mix(h, boost::multiprecision::hash_value(q.denominator()));
  return h;
}
inline Q decimal(std::string s) {
  auto pos = s.find('/');
  if (pos != s.npos)
    return Q(Z(s.substr(0, pos)), Z(s.substr(pos + 1)));
  int e = 0;
  pos = s.find_first_of("eE");
  if (pos != s.npos) {
    e = std::stoi(s.substr(pos + 1));
    s.resize(pos);
  }
  pos = s.find('.');
  if (pos != s.npos) {
    e -= int(s.size() - pos - 1);
    s.erase(pos, 1);
  }
  bool neg = false;
  if (!s.empty() && (s[0] == '-' || s[0] == '+')) {
    neg = s[0] == '-';
    s.erase(0, 1);
  }
  Z n = 0;
  for (char c : s) {
    if (c < '0' || c > '9')
      throw Unsupported("invalid decimal");
    n = n * 10 + (c - '0');
  }
  Z d = 1;
  while (e < 0) {
    d *= 10;
    ++e;
  }
  while (e > 0) {
    n *= 10;
    --e;
  }
  return Q(neg ? -n : n, d);
}
inline Q jq(const J &j) {
  return decimal(j.is_string() ? j.get<std::string>() : j.dump());
}
// The exact rational value of IEEE-style binary bits (sentryward::equivalence::ieeeDyadicValue): an
// all-ones exponent field is read as a finite exponent; callers exclude infinities and NaNs.
inline Q ieee_value(uint64_t bits, unsigned width, unsigned fraction) {
  const auto value = sentryward::equivalence::ieeeDyadicValue(bits, width, fraction);
  const Z significand(value.significand);
  const Q magnitude = value.exponent >= 0 ? Q(significand << value.exponent)
                                          : Q(significand, pow2(unsigned(-value.exponent)));
  return value.negative ? -magnitude : magnitude;
}
using Bounds = std::optional<std::pair<Q, Q>>;
// What a positivity proof (Checker::variance_positivity, VarianceDefinedness) showed of a value.
enum class Positivity : int { unknown = 0, nonnegative = 1, positive = 2 };
struct Facts {
  bool finite = false, pos = false, nn = false;
  // A value is either a finite real or negative infinity. This is not a
  // branch/path set: unknown, NaN, positive infinity and undefined are excluded.
  bool finite_or_neginf = false;
  bool finite_or_negative_infinity() const { return finite || finite_or_neginf; }
};
// The Arena's counters (Arena::stats): a std::map from counter name to count, used as that map
// everywhere (iteration for the counters report, find, contains, string keys). An increment through a
// string literal (stats["name"]) avoids operator[]'s std::string construction (a heap allocation for
// names over 15 characters) and O(log n) name comparisons: a literal's entry is looked up in the map
// once, the first time that literal is used, and its address is kept under the literal's address
// (string literals have static storage and fixed contents; only arguments of array type, i.e.
// literals, take this path; a `const char *` or std::string key goes to the map's operator[]).
// std::map entries never move, and stats is never erased (as the Hot counters below already rely
// on); clear, erase, extract, swap and assignment drop the kept addresses anyway. The map's contents
// (keys, values, order, the point where an entry is created) are exactly those of
// std::map::operator[]. O(1) per increment: a pointer hash and a probe of a table of a few thousand
// words; O(distinct literals) memory.
class StatMap : public std::map<std::string, uint64_t> {
public:
  using Base = std::map<std::string, uint64_t>;
  StatMap() = default;
  StatMap(const StatMap &other) : Base(other) {}
  StatMap(StatMap &&other) noexcept : Base(std::move(other)) { other.forget(); }
  StatMap &operator=(const StatMap &other) {
    forget();
    Base::operator=(other);
    return *this;
  }
  StatMap &operator=(StatMap &&other) noexcept {
    forget();
    Base::operator=(std::move(other));
    other.forget();
    return *this;
  }
  using Base::operator[];
  template <size_t N> uint64_t &operator[](const char (&key)[N]) {
    const char *const literal = key;
    if (literal_used * 2 >= literal_slots.size()) grow_literals();
    const size_t mask = literal_slots.size() - 1;
    for (size_t i = literal_home(literal, mask);; i = (i + 1) & mask) {
      auto &slot = literal_slots[i];
      if (slot.key == literal) return *slot.value;
      if (!slot.key) {
        uint64_t &value = Base::operator[](std::string(literal));
        slot = {literal, &value};
        ++literal_used;
        return value;
      }
    }
  }
  void clear() noexcept {
    forget();
    Base::clear();
  }
  template <class... Args> auto erase(Args &&...args) {
    forget();
    return Base::erase(std::forward<Args>(args)...);
  }
  template <class... Args> auto extract(Args &&...args) {
    forget();
    return Base::extract(std::forward<Args>(args)...);
  }
  void swap(StatMap &other) noexcept {
    forget();
    other.forget();
    Base::swap(other);
  }

private:
  struct LiteralSlot {
    const char *key = nullptr;
    uint64_t *value = nullptr;
  };
  std::vector<LiteralSlot> literal_slots;
  size_t literal_used = 0;
  static size_t literal_home(const char *key, size_t mask) {
    return size_t((uint64_t(reinterpret_cast<uintptr_t>(key)) * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
  }
  void grow_literals() {
    std::vector<LiteralSlot> grown(literal_slots.empty() ? 1024 : 2 * literal_slots.size());
    const size_t mask = grown.size() - 1;
    for (const auto &slot : literal_slots)
      if (slot.key)
        for (size_t i = literal_home(slot.key, mask);; i = (i + 1) & mask)
          if (!grown[i].key) {
            grown[i] = slot;
            break;
          }
    literal_slots.swap(grown);
  }
  void forget() noexcept {
    literal_slots.clear();
    literal_used = 0;
  }
};
struct Node {
  std::string op, tag;
  std::vector<Id> args;
  std::vector<Q> data;
  Facts facts;
  Bounds bounds;
  std::vector<Id> free;
};
// The Arena's node records (Arena::nodes), indexed by Id. Fixed chunks of 2^12 Nodes in one block
// each, found through a vector of chunk addresses: nodes[id] is chunks[id >> 12][id & 4095].
// Records never move (appending adds a chunk; it never relocates one), so a `const Node &` stays
// valid across later appends, as in a std::deque<Node>. Unlike libstdc++'s deque, which holds one
// Node (304 bytes > 512/2) per block, the chunk table has one pointer per 4,096 nodes and stays in
// cache, and an append allocates once per 4,096 nodes. Accessed by index, size, at, back, push_back
// and emplace_back, and iterated in id order (begin/end). Destroys its records in id order.
// Cost: O(1) per access and per append; memory: the records plus one pointer per chunk, with
// at most one partly used chunk (1.19 MiB of address space, touched only as it fills).
class NodeStore {
public:
  static constexpr unsigned chunk_shift = 12;
  static constexpr size_t chunk_size = size_t(1) << chunk_shift, chunk_mask = chunk_size - 1;
  NodeStore() = default;
  NodeStore(const NodeStore &) = delete;
  NodeStore &operator=(const NodeStore &) = delete;
  NodeStore(NodeStore &&other) noexcept
      : chunks(std::move(other.chunks)), count(std::exchange(other.count, 0)) {
    other.chunks.clear();
  }
  NodeStore &operator=(NodeStore &&other) noexcept {
    if (this != &other) {
      release();
      chunks = std::move(other.chunks);
      count = std::exchange(other.count, 0);
      other.chunks.clear();
    }
    return *this;
  }
  ~NodeStore() { release(); }
  size_t size() const noexcept { return count; }
  bool empty() const noexcept { return count == 0; }
  Node &operator[](size_t i) noexcept { return chunks[i >> chunk_shift][i & chunk_mask]; }
  const Node &operator[](size_t i) const noexcept { return chunks[i >> chunk_shift][i & chunk_mask]; }
  // The deque's range check and message (libstdc++ deque::_M_range_check).
  Node &at(size_t i) {
    range_check(i);
    return (*this)[i];
  }
  const Node &at(size_t i) const {
    range_check(i);
    return (*this)[i];
  }
  Node &back() noexcept { return (*this)[count - 1]; }
  const Node &back() const noexcept { return (*this)[count - 1]; }
  void push_back(Node &&n) { emplace_back(std::move(n)); }
  void push_back(const Node &n) { emplace_back(n); }
  // Strong guarantee: a failed chunk allocation or Node construction leaves size() unchanged.
  template <class... Args> Node &emplace_back(Args &&...args) {
    if ((count >> chunk_shift) == chunks.size()) {
      chunks.reserve(chunks.size() + 1);
      chunks.push_back(std::allocator<Node>().allocate(chunk_size));  // cannot throw after reserve
    }
    Node *slot = &(*this)[count];
    ::new (static_cast<void *>(slot)) Node(std::forward<Args>(args)...);
    ++count;
    return *slot;
  }
  template <bool Const> class Iter {
  public:
    using iterator_category = std::random_access_iterator_tag;
    using value_type = Node;
    using difference_type = std::ptrdiff_t;
    using pointer = std::conditional_t<Const, const Node *, Node *>;
    using reference = std::conditional_t<Const, const Node &, Node &>;
    using Store = std::conditional_t<Const, const NodeStore, NodeStore>;
    Iter() = default;
    Iter(Store *s, size_t i) : store(s), index(i) {}
    reference operator*() const { return (*store)[index]; }
    pointer operator->() const { return &(*store)[index]; }
    reference operator[](difference_type d) const { return (*store)[size_t(difference_type(index) + d)]; }
    Iter &operator++() { ++index; return *this; }
    Iter operator++(int) { Iter t = *this; ++index; return t; }
    Iter &operator--() { --index; return *this; }
    Iter operator--(int) { Iter t = *this; --index; return t; }
    Iter &operator+=(difference_type d) { index = size_t(difference_type(index) + d); return *this; }
    Iter &operator-=(difference_type d) { index = size_t(difference_type(index) - d); return *this; }
    friend Iter operator+(Iter it, difference_type d) { return it += d; }
    friend Iter operator+(difference_type d, Iter it) { return it += d; }
    friend Iter operator-(Iter it, difference_type d) { return it -= d; }
    friend difference_type operator-(const Iter &a, const Iter &b) {
      return difference_type(a.index) - difference_type(b.index);
    }
    friend bool operator==(const Iter &a, const Iter &b) { return a.index == b.index; }
    friend auto operator<=>(const Iter &a, const Iter &b) { return a.index <=> b.index; }

  private:
    Store *store = nullptr;
    size_t index = 0;
  };
  using iterator = Iter<false>;
  using const_iterator = Iter<true>;
  iterator begin() noexcept { return {this, 0}; }
  iterator end() noexcept { return {this, count}; }
  const_iterator begin() const noexcept { return {this, 0}; }
  const_iterator end() const noexcept { return {this, count}; }

private:
  std::vector<Node *> chunks;
  size_t count = 0;
  void range_check(size_t i) const {
    if (i >= count)
      throw std::out_of_range("deque::_M_range_check: __n (which is " + std::to_string(i) +
                              ")>= this->size() (which is " + std::to_string(count) + ")");
  }
  void release() noexcept {
    for (size_t i = 0; i < count; ++i) (*this)[i].~Node();
    for (Node *chunk : chunks) std::allocator<Node>().deallocate(chunk, chunk_size);
    chunks.clear();
    count = 0;
  }
};
struct Arena {
  // Immutable node-local facts, modulo 2^256. Unknown bits are not zero bits.
  struct KnownBits { Z zero=0, one=0; bool integer=false; };
  std::unordered_map<Id,KnownBits> known_bits_cache;
  // Resolved one-bit queries and OR slices. Read-only comparison probes only
  // consume this cache; ordinary multi-byte payload slicing adds no entries.
  std::map<std::tuple<Id,unsigned,unsigned>,Id> resolved_bit_slice_cache;
  std::map<std::pair<Id,Id>,Id> coordinate_witness_cache;
  std::map<std::tuple<Id,Id,bool>,bool> reduction_witness_cache;
  // Installed by an importer for the duration of its import (Importer::import): rewrites an eq/ne
  // predicate on a raw 32-bit input word to the same predicate on the typed element, or declines.
  std::function<std::optional<Id>(const std::string &, Id, Id)> word_predicate;
  // Installed by InjectiveSelectChains for one comparison segment when the input contract declares
  // an injective object: the value of an eq/ne predicate between two elements of that object at
  // provably distinct coordinates (InjectiveSelectChains::distinct_elements), else nullopt.
  // Consulted by Checker::instantiate_body only.
  std::function<std::optional<bool>(Id)> injective_predicate;
  // Installed by the comparison's Checker for its lifetime (Checker::call_instances): the instances of a
  // sum reduction Call at every index of its axis, at most `limit` of them. Used by
  // InjectiveSelectChains::one_hot_chain only.
  std::function<std::optional<std::vector<Id>>(Id, size_t)> call_instances;
  bool raw_word32(Id x) const {
    const auto &n = nodes[x];
    return n.op == "readbits" && n.args.size() == 1 && n.data.size() == 1 && n.data[0] == 32;
  }
  // word_shl constructions so far (0: no symbolic left shift exists, so no shifted-bit rule can apply)
  // and, per node, whether a word_shl leaf is reachable through the shells shifted_word_bit reads.
  uint64_t word_shl_requests = 0;
  std::unordered_map<Id,bool> shift_dependent_cache;
  // Words assembled from predicate Selects (packed_predicate_word) and the mode of a bit query on one.
  std::unordered_map<Id,bool> predicate_packed_cache;
  bool packed_bit_mode = false;
  // The exact constant ln 2 = log(2) once created (natural_log2), else invalid. While it is invalid no
  // node carries ln 2 or 1/ln 2, so the base-change and cancellation rules have nothing to do.
  Id exact_ln2 = invalid;
  NodeStore nodes;  // stable records, as a std::deque (NodeStore above)
  // Flat intern index: one (key hash, id) slot per node, linear probing over a
  // power-of-two table at load <= 3/4. Nodes are never erased and an equal key
  // is never inserted twice, so a probe finds at most one match. A probe tests
  // the stored hash before touching any Node; growth walks slots only.
  struct IndexSlot {
    size_t hash;
    Id id;
  };
  std::vector<IndexSlot> intern_index;
  unsigned intern_index_shift = 64;
  StatMap stats;
  // Hot counters keep a pointer to their own stats entry, created by the first
  // increment exactly where stats[key] would create it. stats is never erased
  // and an Arena is neither copied nor moved, so the pointers stay valid and
  // the counters report remains a plain dump of stats.
  enum class Hot : unsigned char {
    intern_requests, add_term_visits, pattern_node_visits, imported_context_nodes,
    canonical_node_visits, normalization_node_visits, local_pattern_candidates,
    ep_body_pattern_anchor_cache_hits, ep_body_target_anchor_cache_hits,
    ep_body_read_anchor_rejections, ep_body_required_call_cache_hits, fold_alpha_root_cache_hits,
    byte_case_no_leaf_rejections, ep_equal_memo_hits, ep_equal_memo_bound_hits, ep_equal_memo_depth_hits, count
  };
  static constexpr std::array<const char *, size_t(Hot::count)> hot_keys{
      "intern_requests", "add_term_visits", "pattern_node_visits",
      "imported_context_nodes", "canonical_node_visits", "normalization_node_visits",
      "local_pattern_candidates", "ep_body_pattern_anchor_cache_hits",
      "ep_body_target_anchor_cache_hits", "ep_body_read_anchor_rejections",
      "ep_body_required_call_cache_hits", "fold_alpha_root_cache_hits",
      "byte_case_no_leaf_rejections", "ep_equal_memo_hits",
      "ep_equal_memo_bound_hits", "ep_equal_memo_depth_hits"};
  std::array<uint64_t *, size_t(Hot::count)> hot_slots{};
  std::chrono::steady_clock::time_point deadline;
  Id zero, one;
  uint64_t ticks = 0;
  Arena(double seconds = 300)
      : deadline(std::chrono::steady_clock::now() +
                 std::chrono::milliseconds(int64_t(seconds * 1000))) {
    zero = constant(0);
    one = constant(1);
    stats["select_max_probe_temporary_nodes"] = 0;
    stats["select_max_probe_ancestor_nodes"] = 0;
  }
  Arena(const Arena &) = delete;
  Arena &operator=(const Arena &) = delete;
  uint64_t &counter(Hot key) {
    auto &slot = hot_slots[size_t(key)];
    if (!slot)
      slot = &stats[hot_keys[size_t(key)]];
    return *slot;
  }
  void check() {
    if ((++ticks & 4095) == 0 && std::chrono::steady_clock::now() > deadline)
      throw Timeout();
  }
  static size_t hash(std::string_view op, std::span<const Id> as,
                     std::span<const Q> ds, std::string_view tag);
  static size_t index_home(size_t h, unsigned shift) {
    return size_t((uint64_t(h) * 0x9E3779B97F4A7C15ULL) >> shift);
  }
  std::optional<Id> find_node(size_t h, std::string_view op, std::span<const Id> as,
                              std::span<const Q> ds, std::string_view tag) const;
  std::optional<Id> find_node(std::string_view op, std::span<const Id> as,
                              std::span<const Q> ds = {}, std::string_view tag = "") const {
    return find_node(hash(op, as, ds, tag), op, as, ds, tag);
  }
  // Every node request takes this one path: check(), intern_requests, probe.
  // A hit returns the existing id and never reads facts or bounds, so make(h)
  // builds them (and the owned key vectors) on a miss only, then insert_node.
  template <class Make>
  Id intern_lazy(std::string_view op, std::span<const Id> as, std::span<const Q> ds,
                 std::string_view tag, Make &&make) {
    check();
    ++counter(Hot::intern_requests);
    const size_t h = hash(op, as, ds, tag);
    if (auto hit = find_node(h, op, as, ds, tag))
      return *hit;
    return make(h);
  }
  Id intern(std::string_view op, std::vector<Id> as = {}, std::vector<Q> ds = {},
            std::string_view tag = "", Facts f = {}, Bounds b = {});
  Id insert_node(size_t h, std::string_view op, std::vector<Id> as, std::vector<Q> ds,
                 std::string_view tag, Facts f, Bounds b);
  Bounds boolean_fold_bounds(std::string_view tag, const std::vector<Id> &as,
                             const std::vector<Q> &ds);
  void reserve_index();
  static void place_index(std::vector<IndexSlot> &slots, unsigned shift, IndexSlot s) noexcept;
  bool depends(Id n, Id v) const {
    return std::binary_search(nodes[n].free.begin(), nodes[n].free.end(), v);
  }
  Id coordinate_at_zero(Id root,Id axis);
  bool reduction_witness_at_zero(Id root,Id axis,const Z &count,bool positive);
  bool positive_at_zero(Id body,Id axis,const Z &count) {
    return reduction_witness_at_zero(body,axis,count,true);
  }
  Facts fold_facts(Id initial,Id body,const Q &count,bool maximum,Id axis=invalid);
  Id constant(const Q &q) {
    return intern_lazy("const", {}, std::span<const Q>(&q, 1), "", [&](size_t h) {
      return insert_node(h, "const", {}, {q}, "", {true, q > 0, q >= 0}, std::pair(q, q));
    });
  }
  std::optional<Q> value(Id n) const {
    if (nodes[n].op == "const")
      return nodes[n].data[0];
    return {};
  }
  Id var(std::string key, Q lo, Q hi);
  Id infinity(int sign) { return intern("infinity", {}, {Q(sign)}, "", {false,false,false,sign<0}); }
  bool neginf(Id n) const {
    return nodes[n].op == "infinity" && nodes[n].data[0] == -1;
  }
  std::vector<std::pair<Id, Q>> terms(Id n);
  Id add(std::vector<Id> xs);
  Id add_terms(std::vector<Id> xs, std::vector<std::pair<Id, Q>> direct);
  // The rule blocks of add_terms over its merged terms (arena_arithmetic.hpp), in this order.
  void remainder_normal_forms(std::map<Id, Q> &ts);
  void nested_ceiling_quotients(std::map<Id, Q> &ts);
  void merge_adjacent_bit_fields(std::map<Id, Q> &ts);
  void recombine_remainders(std::map<Id, Q> &ts);
  Id add_scaled(const std::vector<Id> &args, const std::vector<Q> &coefficients, const Q &scale);
  Id add_node(std::vector<Id> as, std::vector<Q> ds);
  Id neg(Id n) { return mul({constant(-1), n}); }
  Id sub(Id a, Id b) { return add({a, neg(b)}); }
  Id mul(std::vector<Id> xs);
  Id floor_value(Id n, Bounds established = {});
  Id exponential(Id n, bool base2);
  Id exp2(Id n) { return exponential(n, true); }
  Id exp(Id n) { return exponential(n, false); }
  static bool valid_comparison(const std::string &op) {
    return op=="eq" || op=="ne" || op=="lt" || op=="le" || op=="gt" || op=="ge";
  }
  static std::string reverse_comparison(const std::string &op);
  static std::string complement_comparison(const std::string &op);
  struct SignComparison {
    Id source; unsigned bit; bool negative;
  };
  std::optional<SignComparison> sign_comparison(const std::string &op,Id a,Id b) const;
  // A virtual unit-coefficient product is a bounded vector of existing factor
  // IDs, NOT a newly interned Mul. This replaces terms() for comparison queries:
  // terms() is a constructor and can intern a stripped product.
  using ComparisonAtom = std::vector<Id>;
  struct ComparisonDifference {
    std::map<ComparisonAtom,Q> coefficients;
    Q offset=0;
  };
  static constexpr size_t max_comparison_terms=32;
  std::optional<ComparisonDifference> comparison_difference(Id a,Id b) const;
  struct ComparisonDescription {
    enum Kind { Raw, Affine, Constant, NotPrepared } kind=Raw;
    std::string op;
    Id lhs=invalid,rhs=invalid;
    ComparisonDifference form;
    Q threshold=0;
    bool truth=false;
  };
  struct BooleanComparisonStep {
    Id resolved=invalid;
    bool scaled=false,complemented=false;
  };
  BooleanComparisonStep normalize_boolean_comparison(std::string &op,Id &a,Id &b) const;
  ComparisonDescription normalize_comparison(std::string op,Id a,Id b,
      std::optional<ComparisonDifference> form) const;
  ComparisonDescription describe_comparison(std::string op,Id a,Id b) const;
  static bool same_comparison(const ComparisonDescription &a,const ComparisonDescription &b);
  bool select_is_max(Id p,Id a,Id b) const;
  std::optional<Id> encoding_comparison(const std::string &p, Id lhs, Id rhs);
  Id compare(std::string p, Id a, Id b);
  std::pair<Q, Q> guarded_bounds(Id p, Id arm, bool taken) const;
  int guarded_reciprocal(const Node &c, Id arm, bool on_true) const;
  Id select(Id p, Id a, Id b, bool infer_bounds = false);
  Id clamp(Id x, Q lo, Q hi);
  // Rule (saturating split remainder, arena_comparison.hpp): an interval for x = c (z - clamp(z, l, h)), the scaled
  // remainder of one stage of a saturating split of a finite z, from z's own range. No node is built.
  // split_stage_clamps: clamp requests whose argument is a sum holding a clamp term (Arena::clamp).
  uint64_t split_stage_clamps = 0;
  static constexpr unsigned split_remainder_depth = 8;
  static constexpr size_t split_remainder_terms = 64;
  std::optional<std::pair<Q,Q>> split_remainder_range(Id x, unsigned depth = 0) const;
  Id first_argmax(std::vector<std::pair<Q,Id>> members);
  std::set<Id> max_leaves(Id value) const;
  std::vector<std::pair<Q,Id>> tournament_members(Id arm,Id compared);
  std::optional<std::pair<Id,std::vector<Q>>> argmax_point_set(Id predicate);
  std::optional<Id> argmax_point_select(Id p,Id a,Id b);
  std::optional<std::pair<Id,Id>> max_selection_operands(Id p) const;
  Id tournament_maximum(Id x,Id y);
  std::optional<Id> masked_maximum(const std::set<Id> &leaves);
  // A masked tournament leaf select(G == d, c, u): G first_argmax, d and c constants.
  struct MaskedLeaf { Id argmax=invalid; Q index, mask; Id payload=invalid; };
  std::optional<MaskedLeaf> masked_leaf(Id w);
  std::optional<Id> payload_tournament_select(Id p,Id a,Id b);
  // Tournaments with several masks (arena_masked_tournament.hpp).
  struct MultiMaskedLeaf { Q index; std::vector<Id> argmaxes; Id payload=invalid; };
  static constexpr unsigned multi_mask_limit = 64;
  std::optional<MultiMaskedLeaf> multi_masked_leaf(Id w);
  bool carries_nonnegative_maximum(Id payload, Id compared, unsigned depth = 0);
  std::optional<Id> multi_mask_payload_tournament_select(Id p,Id a,Id b);
  std::optional<std::pair<bool,bool>> multi_masked_maximum_sign(const std::set<Id> &leaves);
  std::optional<Id> tournament_select(Id p,Id a,Id b,bool leaf);
  Id maximum(std::vector<Id> xs);
  // Interval of the values a floating value can take as a finite element of its storage type,
  // from typed input reads (nan and infinity inputs are outside the ideal-real model) through
  // max, Max folds, selections and constant scalings. Either end may be unknown. O(depth-bounded).
  std::pair<std::optional<Q>,std::optional<Q>> storage_range(Id x,unsigned depth=0) const;
  // Memo of storage_range per node (a pure function of immutable node data).
  mutable std::unordered_map<Id,std::pair<std::optional<Q>,std::optional<Q>>> storage_range_cache;
  Id bitxor(Id x, Id y);
  Id absolute(Id x);
  Id natural_log2();
  Id inverse_natural_log2() { return recip(natural_log2()); }
  bool is_natural_log2(Id n) const { return exact_ln2 != invalid && n == exact_ln2; }
  bool is_inverse_natural_log2(Id n) const {
    const auto &x = nodes[n];
    return exact_ln2 != invalid && x.op == "recip" && x.args.size() == 1 && x.args[0] == exact_ln2;
  }
  void natural_log2_factors(std::vector<Id> &factors);
  std::optional<std::pair<Id,Id>> exponent_bases(Id natural, Id binary);
  Q scale_of(Id x) const;
  std::pair<Q,Id> positive_scale(Id x);
  std::optional<Id> common_positive_scale(const std::vector<Id> &xs, const std::optional<Q> &largest);
  bool positive_view(Id s) const;
  Id logarithm(Id x, bool base2 = false);
  Id power(Id base, Id exponent);
  bool nonzero(Id n) {
    auto v = value(n);
    return (v && *v != 0) || (nodes[n].facts.finite && nodes[n].facts.pos);
  }
  Id recip(Id n);
  using Factors = std::pair<std::map<Id, int>, Q>;
  Factors factors(Id n);
  static std::map<Id, int> common(const std::map<Id, int> &a,
                                  const std::map<Id, int> &b);
  Id product(Factors f, const std::map<Id, int> &remove = {});
  Id divide(Id x, Id y);
  Id factor_sum(Id n);
  KnownBits known_bits(Id root);
  Id word_or(Id lhs,Id rhs,unsigned width);
  Id word_shr(Id source, Id shift, unsigned width, bool sign);
  Id word_shl(Id source, Id shift, unsigned width);
  Id signed_word(Id source,unsigned width);
  std::optional<Id> signed_arm(Id x,unsigned width);
  // A finite value proved to be 0 or 1: integer known bits and bounds within [0, 1]. O(known_bits).
  bool boolean_node(Id q) {
    const auto &b=nodes[q].bounds;
    return nodes[q].facts.finite && b && b->first>=0 && b->second<=1 && known_bits(q).integer;
  }
  // A product of Booleans (op mul, a 0/1 integer): what Arena::select returns for select(b, 1, 0).
  bool boolean_product(Id q) { return nodes[q].op=="mul" && boolean_node(q); }
  bool boolean_implies(Id c,Id q);
  std::optional<Id> sentinel_clamp(Id p, Id yes, Id no);
  Id neginf_max_comparison(Id c) const;
  // The conditions q forced by m = -inf, for a value Max m: m = max(x_1, ..., x_n) through nested
  // Max nodes and positive constant multiples k * m' (k > 0). When m = -inf every leaf x is -inf (a
  // finite leaf would make m finite; no leaf may be +inf or undefined: each is checked to be finite
  // or -inf). A leaf select(q, -inf, h) with h finite is -inf exactly when q != 0, and so is a raw sum
  // c * select(q, -inf, h) + (finite terms) with c > 0. So m = -inf forces q != 0 for each such leaf.
  // Leaves of any other form force nothing. At most neginf_max_visit_limit visited nodes (else no
  // conditions): a running maximum over n masked scores has about 2n nodes. Memoized per m.
  // O(visited nodes).
  static constexpr size_t neginf_max_visit_limit = size_t(1) << 15;
  std::unordered_map<Id, std::vector<Id>> neginf_max_cache;
  const std::vector<Id> &neginf_max_conditions(Id m) {
    if (auto it = neginf_max_cache.find(m); it != neginf_max_cache.end()) return it->second;
    std::vector<Id> conditions, todo{m};
    std::unordered_set<Id> seen{m};
    size_t visits = 0;
    const auto masked_leaf = [&](Id s) -> Id {
      const auto &n = nodes[s];
      if (n.op == "select" && n.args.size() == 3 && neginf(n.args[1]) && nodes[n.args[2]].facts.finite)
        return n.args[0];
      return invalid;
    };
    while (!todo.empty()) {
      if (++visits > neginf_max_visit_limit) { conditions.clear(); break; }
      const Id id = todo.back(); todo.pop_back();
      const auto &n = nodes[id];
      if (!n.facts.finite_or_negative_infinity()) { conditions.clear(); break; }
      if (n.op == "max" || (n.op == "mul" && n.args.size() == 1 && n.data.size() == 1 && n.data[0] > 0)) {
        for (Id x : n.args) if (seen.insert(x).second) todo.push_back(x);
        continue;
      }
      Id q = masked_leaf(id);
      if (q == invalid && n.op == "add_raw" && n.args.size() == n.data.size()) {
        size_t extended = 0; Id found = invalid;
        for (size_t i = 0; i < n.args.size(); ++i) {
          if (nodes[n.args[i]].facts.finite) continue;
          ++extended;
          if (n.data[i] > 0) found = masked_leaf(n.args[i]);
        }
        if (extended == 1) q = found;
      }
      if (q != invalid && std::find(conditions.begin(), conditions.end(), q) == conditions.end())
        conditions.push_back(q);
    }
    ++stats["neginf_max_condition_scans"];
    return neginf_max_cache.emplace(m, std::move(conditions)).first->second;
  }
  bool neginf_forces_zero(Id c, Id x);
  std::optional<Id> neginf_sum_condition(Id s);
  std::optional<Id> neginf_guarded_arm(Id p, Id arm);
  bool zero_preserving(Id s, Id g, unsigned depth = 0) const;
  std::optional<Id> zero_guarded_quotient_arm(Id p, Id arm);
  // Rule (same-condition selection inside an arm, arena_nonfinite.hpp): the conditions of every Select built so far (a
  // Select on a condition no Select has used cannot occur in an arm).
  std::unordered_set<Id> select_conditions;
  static constexpr unsigned same_condition_depth_limit = 6;
  static constexpr size_t same_condition_visit_limit = 64;
  std::optional<Id> same_condition_arm(Id p, Id arm, bool truth);
  std::optional<Id> rewrite_arm(Id arm, const std::function<std::optional<Id>(Id)> &replace, bool integer_ops);
  // The rules of arena_thresholds.hpp: real regions of a compared value, threshold chains as
  // indicator sums, comparisons decided on an arm's region, the boundary point of a one-sided guard, the
  // canonical indicator of a sum term, and the least nonzero magnitude of a value built from typed reads.
  struct RealRegion { std::optional<Q> lo, hi; bool lo_open = false, hi_open = false; };
  std::optional<std::pair<Id, Q>> compared_with_constant(Id q) const;
  std::optional<RealRegion> comparison_region(Id q, bool holds) const;
  std::optional<bool> decide_on_region(Id q, Id x, const RealRegion &r) const;
  std::optional<std::pair<Id, RealRegion>> chain_region(Id p, bool holds) const;
  struct DecidedIndicator { Id q; Q z0, z1; bool holds, canonical; };
  std::optional<DecidedIndicator> decided_indicator(Id t, Id x, const RealRegion &r);
  Id indicator_select(Id q);
  std::unordered_map<Id, Id> indicator_select_cache;
  std::optional<std::pair<Id, Id>> region_decided_arms(Id p, Id a, Id b);
  std::optional<Id> boundary_point_select(Id p, Id a, Id b);
  std::optional<std::pair<Id, Q>> indicator_term(Id n);
  // Number of comparison nodes of a value with a constant (counted when the node is created): the gate of
  // region_decided_arms (a value compared once has no other comparison inside an arm to decide).
  std::unordered_map<Id, unsigned> constant_comparisons;
  std::optional<Q> least_nonzero_magnitude(Id x, unsigned depth = 0) const;
  mutable std::unordered_map<Id, std::optional<Q>> least_nonzero_magnitude_cache;
  std::optional<Id> nested_boolean_select(Id p, Id a, Id b);
  Id bit_slice(Id source,unsigned lo,unsigned count);
  Id compute_bit_slice(Id source,unsigned lo,unsigned count);
  std::optional<Id> masked_field_slice(Id source,unsigned lo,unsigned count);
  // One bit of a word built from symbolic left shifts, with what it says about a shift count when it
  // comes from one word_shl leaf alone: [count == rhs] (equal) or [count > rhs] (above).
  struct ShiftedBit {
    enum Kind { other, equal, above } kind = other;
    Id value = invalid, count = invalid, rhs = invalid;
    bool shifted = false; // a word_shl leaf decided it
    bool predicate = false; // a Select of two constant bits (its Boolean condition) decided it
  };
  using ShiftedBitMemo = std::map<std::pair<Id,Id>,std::optional<ShiftedBit>>;
  static constexpr size_t shifted_bit_visit_limit = 4096;
  static constexpr unsigned shifted_bit_depth_limit = 64;
  bool shift_dependent(Id root);
  std::optional<Id> shifted_word_bit(Id v, Id position);
  bool predicate_packed_word(Id root);
  std::optional<Id> packed_predicate_bit(Id v, Id position);
  std::optional<Id> shifted_word_mask(Id v, const Z &mask);
  std::optional<Id> packed_predicate_mask(Id v, const Z &mask);
  bool valid_bit_position(Id position) {
    const auto &b=nodes[position].bounds;
    return b && nodes[position].facts.finite && b->first>=0 && b->second<Q(256) && known_bits(position).integer;
  }
  std::optional<ShiftedBit> visit_shifted_bit(Id v, Id position, unsigned depth, ShiftedBitMemo &memo,
                                              size_t &visits);
  std::optional<ShiftedBit> compute_shifted_bit(Id v, Id position, unsigned depth, ShiftedBitMemo &memo,
                                                size_t &visits);
  std::optional<ShiftedBit> absorbed_shift_guard(Id p, const ShiftedBit &yes, const ShiftedBit &no);
  static std::optional<Q> decide_shifted_leaf(ShiftedBit::Kind kind, const std::pair<Q,Q> &counts,
                                              const std::pair<Q,Q> &rhs);
  Id count_comparison(ShiftedBit::Kind kind, Id count, Id rhs);
  std::optional<Id> boolean_select(Id q, bool when_true, bool when_false);
  std::optional<std::tuple<Id,Q,Q>> selected_constants(Id e, unsigned depth=0);
  // Where a Select condition p has a known truth and v (compared by p with a constant) lies in an
  // integer interval.
  struct GuardRegion { Id p; bool truth; Id v; std::pair<Q,Q> interval; };
  std::optional<bool> decided_condition(Id q, const GuardRegion &g);
  static constexpr unsigned guard_region_depth_limit = 8;
  std::optional<std::pair<Q,Q>> interval_on(Id e, const GuardRegion &g, unsigned depth=0);
  std::optional<Q> affine_on(Id e, const GuardRegion &g, unsigned depth=0);
  std::optional<std::pair<Q,Q>> count_interval(Id p, Id x, bool holds);
  std::optional<Id> concatenated_byte_view(Id source);
  std::optional<Id> shifted_byte_view_slice(Id source,unsigned lo,unsigned count);
  static Z common_factor(const std::vector<std::pair<Id, Q>> &ts, Z d);
  Id idiv(Id n, Z d);
  Id imod(Id n, Z d);
  Id floor_quotient(Id x, Id y);
  bool proved_positive_integer(Id y);
  Id read(std::string alloc, std::vector<Id> coords, std::string type,
          Bounds b = {});
  std::string render(Id id, int depth = 4) const;
  std::string render_shared(Id root, int depth, std::size_t limit) const;
};
} // namespace rg

#include "arena_storage.hpp"
#include "arena_arithmetic.hpp"
#include "arena_comparison.hpp"
#include "arena_maximum.hpp"
#include "arena_masked_tournament.hpp"
#include "arena_scalar_functions.hpp"
#include "arena_words.hpp"
#include "arena_nonfinite.hpp"
#include "arena_thresholds.hpp"
#include "arena_bit_analysis.hpp"
#include "arena_integer.hpp"
#include "arena_render.hpp"
