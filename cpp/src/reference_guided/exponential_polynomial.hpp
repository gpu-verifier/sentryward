#include <unordered_set>
#pragma once
#include <memory_resource>
#include <source_location>
#include "core.hpp"
#include "alpha_identity.hpp"

namespace rg {
// Proof-local sparse normal forms. Arena remains compact and immutable; opaque
// nodes (reads, calls, folds, sqrt, integer operations) retain their identities.
struct ExponentialPolynomialBudget {
  size_t terms = 512, degree = 24, depth = 128, cached_terms = 32768;
  uint64_t work = 100000;
  size_t coefficient_bits = 4096, new_nodes = 20000;
  // Capacity of the reuse cache shared across queries (a cache size, not a work bound: a full
  // cache is cleared before the next query); cached_terms bounds one query's stored terms.
  // 2^21 terms (and at most 2^21 entries per map): a full cache is dropped whole, so a capacity
  // below the working set of one output family's queries discards the normal forms that every
  // family shares (the online-softmax state terms) and recomputes them after each drop.
  // Memory: at most 2^21 stored terms per engine.
  size_t shared_cached_terms = size_t(1) << 21;
};
class ExponentialPolynomial {
  // Memory of every normal form of this engine. The polynomials (map nodes, monomial keys) are allocated from one pool
  // owned by the engine, so building and freeing them (the per-query cache at every query, the shared cache at every
  // eviction) does not go through the global heap. Only the memory source differs from the default allocator; the
  // containers and their order (lexicographic monomials, as std::vector) are the standard ones.
  // Declared first: destroyed after the containers that use it.
  std::pmr::unsynchronized_pool_resource pool;
public:
  using Monomial = std::pmr::vector<Id>;
  using Polynomial = std::pmr::map<Monomial, Q>;
  // A decline is an error return, not an exception: fail() keeps the Miss in `miss` and sets `missed`; every function
  // that can decline returns at once when `missed` is set (on entry and after each call that can decline), before any
  // other effect, so a decline has the work, nodes, caches, statistics and hits of an exception thrown at that point;
  // the catch sites (equal, canonicalize, logarithm_polynomial) read and clear it. literal and site: a bound of a
  // deterministic quantity (term count, degree, coefficient bits) records its reason
  // and the site its route-bound hit was recorded at, so a memoized decline can record the same hit (equal_memo).
  struct Miss { const char *reason = ""; const char *literal = nullptr; std::source_location site{}; bool depth = false; };
  Arena &arena;
  FoldAlphaIdentity alpha;
  ExponentialPolynomialBudget budget;
  std::string last_failure;
  uint64_t work = 0;
  bool profiling = false, reuse_cache = false;
  struct Timer {
    uint64_t *total; std::chrono::steady_clock::time_point start;
    Timer(uint64_t *p) : total(p) { if(total) start=std::chrono::steady_clock::now(); }
    ~Timer(){if(total)*total+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();}
  };
  struct Visits {
    uint64_t requests=0, unique_query_nodes=0, repeated_across_queries=0,
      previously_completed=0, shared_hits=0, computations=0;
    std::vector<uint64_t> seen, completed;
  };
  Visits poly_visits, normal_visits, fraction_visits;
  uint64_t query=0, equal_ns=0, reset_ns=0, polynomial_ns=0, fraction_ns=0, cross_ns=0,
    match_ns=0, instantiate_ns=0, body_scalar_ns=0, shared_evictions=0;
  J profile() const {
    auto visits=[](const Visits &v){return J{{"requests",v.requests},{"unique_query_nodes",v.unique_query_nodes},
      {"repeated_across_queries",v.repeated_across_queries},{"previously_completed",v.previously_completed},
      {"shared_hits",v.shared_hits},{"computations",v.computations}};};
    return {{"enabled",profiling},{"reuse_cache",reuse_cache},{"query_count",query},
      {"equal_s",equal_ns/1e9},{"reset_s",reset_ns/1e9},{"ordinary_polynomial_s",polynomial_ns/1e9},
      {"fraction_witness_s",fraction_ns/1e9},{"cross_product_s",cross_ns/1e9},
      {"match_total_s",match_ns/1e9},{"body_instantiation_s",instantiate_ns/1e9},
      {"body_scalar_s",body_scalar_ns/1e9},{"candidate_discovery_and_bookkeeping_s",(match_ns-instantiate_ns-body_scalar_ns)/1e9},
      {"polynomial",visits(poly_visits)},{"normal",visits(normal_visits)},
      {"fraction",visits(fraction_visits)},{"shared_evictions",shared_evictions}};
  }
private:
  std::set<Id> conditional_nodes, conditional_nonzero;
  size_t initial_nodes, stored_terms = 0; bool missed = false; Miss miss{}; const Polynomial none{&pool};
  Id inverse_log2 = invalid; void fail(const Miss &m) { missed = true; miss = m; }
  std::pmr::map<Id, Polynomial> cache{&pool};
  // Shared normal forms this query has charged to its budget, used in place: a shared entry is
  // never erased during a query (clear_shared runs only between queries, after reset_query),
  // so the reference stays valid, and the per-query budget is charged once, as a copy into
  // `cache` was. Saves copying (often large) polynomials into every query.
  std::unordered_map<Id, const Polynomial *> shared_refs;
  std::unordered_map<Id, Id> normal_cache;
  struct Fraction { Id numerator, denominator; };
  std::unordered_map<Id, Fraction> fraction_cache;
  std::pmr::map<Id,Polynomial> shared_poly{&pool};
  std::unordered_map<Id,Id> shared_normal;
  std::unordered_map<Id,Fraction> shared_fraction;
  size_t shared_terms=0;
  bool shared_full=false;
  void observe(Visits &v,Id id) {
    if(!profiling)return;
    ++v.requests;
    if(v.seen.size()<=id){v.seen.resize(size_t(id)+1);v.completed.resize(size_t(id)+1);}
    if(v.seen[id]!=query){++v.unique_query_nodes;if(v.seen[id])++v.repeated_across_queries;
      if(v.completed[id] && v.completed[id]<query)++v.previously_completed;
      v.seen[id]=query;
    }
  }
  void computed(Visits &v,Id id) {if(profiling){++v.computations;v.completed[id]=query;}}
  Polynomial fresh() { return Polynomial(&pool); }
  Monomial key_buffer() { return Monomial(&pool); }
  void clear_shared(){shared_poly.clear();shared_normal.clear();shared_fraction.clear();shared_terms=0;shared_full=false;
    clear_memos();
    // Every polynomial of this engine lives in the per-query cache, the shared cache or a computation on the stack;
    // clear_shared runs between queries (equal() after reset_query, reset()), so with the per-query cache empty no
    // pool block is in use and the pool returns its memory to the heap: the engine keeps no more than the
    // normal forms of one shared-cache lifetime. Allocation only; no result changes.
    if (cache.empty()) pool.release();}
  // Memo of completed scalar equalities. Key (left, right) in this order; value: how the query ended. Only a query that
  // ended in a computed answer (a polynomial or fraction proof, or a nonzero normal form / cross product) is stored,
  // and only when the shared cache stored everything the query computed (shared_full false at its end, so it was false
  // throughout). The memo is cleared with the shared cache (every clear_shared) and when the budget changes. Exactness:
  // while the shared cache is not cleared it only grows, so a repeated query would find its two roots (and in the
  // fraction case both fractions, the four cross-product factors and every exponent normal form of the cross product)
  // as shared entries, charge at most what the first query charged (work, stored terms, depth, new nodes: none, every
  // node exists), compute the same maps and give the same answer, with the same statistics (replayed below) and no
  // change of the shared cache, the Arena or the alpha identity. A memo hit gives that answer without the lookups. Not
  // used in partial-function mode (conditional sets) or with profiling. O(1) per query; bounded by entry count (a full
  // memo is cleared, which only costs recomputation).
  // bound_decline: the query ended at a route bound of a quantity the normal forms determine (Miss with a
  // literal: terms, degree, coefficient bits) and recorded exactly that one hit (no other hit or stack hit, so no
  // bound was hit and swallowed on the way). A repeated query retraces the same computation with every completed
  // normal form found in the shared cache and its work, stored terms and new nodes at most the first query's at each
  // step (the same call path, so the same depths); it reaches the same bound at the same site, with the same hit,
  // the same ep_decline_ statistic and, when it failed in the cross product, the same ep_cross_products increment.
  enum class EqualOutcome : unsigned char { polynomial_proof, normal_form_differs, fraction_proof, cross_product_differs,
                                            bound_decline };
  struct EqualMemo { EqualOutcome outcome; bool cross = false; const char *reason = nullptr; std::source_location site{}; };
  std::unordered_map<uint64_t, EqualMemo> equal_memo;
  // Depth declines. The cacheable frames (polynomial, normal, fraction of a node not found in any cache) on the
  // call path, kept by a guard per frame; at a depth bound the path is copied to depth_chain. A query that ended at
  // the depth bound with that one hit is retraced by a repeat along the same call path (its ancestors were computing,
  // so not stored, and the query-local caches start empty): every other node it needs is found or computed as
  // in the first query, with work and stored terms at most the first query's at each step, and the same depths. So the repeat
  // ends at the same depth bound, at the same site, unless an ancestor on the path has since been stored in the
  // shared cache (completed from a shallower path by another query), which would cut the path. The memo answers a
  // repeat only after checking that no node of the recorded path is in its shared cache (O(path) lookups), with the
  // same hit (DepthHit at the same site, at the current round scale), statistics and cross-product increment.
  struct Frame { unsigned char kind; Id id; };
  std::vector<Frame> frames, depth_chain;
  struct FrameGuard {
    std::vector<Frame> &f;
    FrameGuard(std::vector<Frame> &v, unsigned char kind, Id id) : f(v) { f.push_back({kind, id}); }
    ~FrameGuard() { f.pop_back(); }
  };
  struct DepthMemo { bool cross = false; std::source_location site{}; std::vector<Frame> chain; };
  std::unordered_map<uint64_t, DepthMemo> depth_memo;
  size_t depth_memo_frames = 0;
  static constexpr size_t depth_memo_frame_limit = size_t(1) << 23;
  bool stored_on_path(const std::vector<Frame> &chain) const {
    for (const Frame &f : chain)
      if (f.kind == 0 ? shared_poly.contains(f.id) : f.kind == 1 ? shared_normal.contains(f.id) : shared_fraction.contains(f.id))
        return true;
    return false;
  }
  void clear_memos() { equal_memo.clear(); depth_memo.clear(); depth_memo_frames = 0; }
  ExponentialPolynomialBudget equal_memo_budget;
  static constexpr size_t equal_memo_entries = size_t(1) << 20;
  static bool same_budget(const ExponentialPolynomialBudget &x, const ExponentialPolynomialBudget &y) {
    return x.terms == y.terms && x.degree == y.degree && x.depth == y.depth && x.cached_terms == y.cached_terms &&
           x.work == y.work && x.coefficient_bits == y.coefficient_bits && x.new_nodes == y.new_nodes &&
           x.shared_cached_terms == y.shared_cached_terms;
  }
  [[nodiscard]] bool tick() {
    arena.check();
    if (++work > budget.work) { sentryward::work_bounds::Hit(); fail(Miss{"work"}); return true; }
    if (arena.nodes.size() - initial_nodes > budget.new_nodes) { sentryward::work_bounds::Hit(); fail(Miss{"new_nodes"}); return true; }
    return false; }
  // A route bound on a quantity the normal form itself determines (term count, degree, coefficient bits, exponent
  // arity): a hit recorded at the caller's call site (`site`), and a Miss that says so.
  void bounded(const char *why, const std::source_location site = std::source_location::current()) {
    sentryward::work_bounds::Hit(site); fail(Miss{why, why, site});
  }
  [[nodiscard]] bool depth_check(size_t depth) {
    if (tick()) return true;
    if (depth > budget.depth) { depth_chain = frames; const auto site = std::source_location::current(); sentryward::work_bounds::DepthHit(site); fail(Miss{"depth", nullptr, site, true}); return true; }
    return false; }
  size_t bits(const Z &x) const {
    return x == 0 ? 0 : size_t(boost::multiprecision::msb(x < 0 ? -x : x)) + 1;
  }
  [[nodiscard]] bool coefficient(const Q &q) {
    if (bits(q.numerator()) > budget.coefficient_bits ||
        bits(q.denominator()) > budget.coefficient_bits) { bounded("coefficient_bits"); return true; } return false;
  }
  void insert(Polynomial &p, Monomial key, const Q &value) {
    if (missed || tick() || coefficient(value)) return;
    if (key.size() > budget.degree) { bounded("degree"); return; }
    if (value == 0) return;
    auto [it, added] = p.try_emplace(std::move(key), Q(0));
    (void)added;
    it->second += value;
    if (coefficient(it->second)) return;
    if (it->second == 0) p.erase(it);
    if (p.size() > budget.terms) bounded("terms");
  }
  // insert() for a key that stays owned by the caller: the key is copied only when it is a new term. The same checks in
  // the same order (tick, coefficient bits, degree, zero value, the summed coefficient's bits, erase at zero, term
  // count), so the same polynomial, the same work count and the same Miss at the same point. O(log terms) per term, no
  // copy of an existing key.
  void insert_existing(Polynomial &p, const Monomial &key, const Q &value) {
    if (missed || tick() || coefficient(value)) return;
    if (key.size() > budget.degree) { bounded("degree"); return; }
    if (value == 0) return;
    auto it = p.lower_bound(key);
    if (it == p.end() || it->first != key) it = p.emplace_hint(it, key, Q(0));
    it->second += value;
    if (coefficient(it->second)) return;
    if (it->second == 0) p.erase(it);
    if (p.size() > budget.terms) bounded("terms");
  }
  void add(Polynomial &to, const Polynomial &from, const Q &scale = Q(1)) {
    if (missed || coefficient(scale)) return;
    // scale * value is value when scale is 1 (no product computed).
    if (scale == 1) { for (const auto &[key, value] : from) { insert_existing(to, key, value); if (missed) return; } }
    else for (const auto &[key, value] : from) { insert_existing(to, key, scale * value); if (missed) return; }
  }
  // Every exponential in a product contributes its exponent to one sum per
  // base. exp and exp2 remain distinct; no approximate log(2) conversion. The
  // only base change is exact: a term carrying the ideal constant ln 2 (or
  // 1/ln 2) moves to the other base (Arena::exponent_bases), and ln 2 * (1/ln 2)
  // cancels.
  Monomial product_key(const Monomial &left, const Monomial &right, size_t depth) {
    if (missed || tick()) return key_buffer();
    if (left.size() + right.size() > budget.degree) { bounded("degree"); return key_buffer(); }
    Monomial result = key_buffer();
    std::vector<Id> natural, binary;
    for (const auto *part : {&left, &right}) for (Id id : *part) {
      const Node &n = arena.nodes[id];
      if (n.op == "exp") natural.push_back(n.args[0]);
      else if (n.op == "exp2") binary.push_back(n.args[0]);
      else result.push_back(id);
    }
    for (bool cancelled = true; cancelled;) {
      const auto ln2 = std::find_if(result.begin(), result.end(), [&](Id f) { return arena.is_natural_log2(f); });
      const auto inverse = std::find_if(result.begin(), result.end(), [&](Id f) { return arena.is_inverse_natural_log2(f); });
      cancelled = ln2 != result.end() && inverse != result.end();
      if (cancelled) {
        const size_t i = size_t(ln2 - result.begin()), j = size_t(inverse - result.begin());
        result.erase(result.begin() + std::max(i, j));
        result.erase(result.begin() + std::min(i, j));
      }
    }
    Id natural_exponent = natural.empty() ? arena.zero : exponent_normal(arena.add(natural), depth + 1); if (missed) return key_buffer();
    Id binary_exponent = binary.empty() ? arena.zero : exponent_normal(arena.add(binary), depth + 1); if (missed) return key_buffer();
    if (auto bases = arena.exponent_bases(natural_exponent, binary_exponent)) {
      natural_exponent = exponent_normal(bases->first, depth + 1); if (missed) return key_buffer();
      binary_exponent = exponent_normal(bases->second, depth + 1); if (missed) return key_buffer();
    }
    auto append = [&](Id exponent, bool base2) {
      if (exponent == arena.zero) return;
      Id value = arena.exponential(exponent, base2);
      const Node &v = arena.nodes[value];
      // A residual base change returns exp(.)*exp2(.): keep each as its own factor.
      if (v.op == "mul" && v.data[0] == 1 && std::all_of(v.args.begin(), v.args.end(), [&](Id f) {
            return arena.nodes[f].op == "exp" || arena.nodes[f].op == "exp2"; })) {
        const auto factors = v.args;
        for (Id f : factors) result.push_back(alpha.representative(f));
      } else if (value != arena.one) result.push_back(alpha.representative(value));
    };
    append(natural_exponent, false); append(binary_exponent, true);
    std::sort(result.begin(), result.end());
    return result;
  }
  Polynomial multiply(const Polynomial &left, const Polynomial &right, size_t depth) {
    Polynomial result = fresh(); if (missed) return result;
    for (const auto &[lk, lv] : left) for (const auto &[rk, rv] : right)
      { insert(result, product_key(lk, rk, depth), lv * rv); if (missed) return result; }
    return result;
  }
  Id emit(const Polynomial &p) {
    if (missed) return invalid; std::vector<Id> terms;
    terms.reserve(p.size());
    for (const auto &[key, value] : p) {
      if (tick()) return invalid;
      std::vector<Id> factors(key.begin(), key.end());
      factors.push_back(arena.constant(value));
      terms.push_back(arena.mul(std::move(factors)));
    }
    return arena.add(std::move(terms));
  }
  Id normal(Id root, size_t depth) {
    if (missed || depth_check(depth)) return invalid;
    observe(normal_visits,root);
    if (auto it = normal_cache.find(root); it != normal_cache.end()) return it->second;
    if(reuse_cache)if(auto it=shared_normal.find(root);it!=shared_normal.end()){
      ++normal_visits.shared_hits;normal_cache.emplace(root,it->second);return it->second;}
    Id result;
    { FrameGuard frame(frames, 1, root); result = emit(polynomial(root, depth + 1)); } if (missed) return invalid;
    normal_cache.emplace(root, result);computed(normal_visits,root);
    if(reuse_cache && !shared_full){if(shared_normal.size()<budget.shared_cached_terms)shared_normal.emplace(root,result);else shared_full=true;}
    return result;
  }
  bool nonzero(Id id) {
    const auto &n = arena.nodes[id];
    return (!conditional_nonzero.empty() && conditional_nonzero.contains(alpha.representative(id))) || arena.nonzero(id) || (n.facts.finite && n.bounds &&
                            (n.bounds->first > 0 || n.bounds->second < 0));
  }
  // Preserve a compact fraction witness: repeated prefix construction must
  // not flatten/copy all earlier factors or summands (quadratic on a DAG chain).
  // The same request as Arena::intern (check(), intern_requests, probe; on a miss the same node with the same facts),
  // through Arena::intern_lazy with the key on the stack: the argument and data vectors are built only for a new
  // node. Same node, same creation order, same counters. O(1) per call.
  const std::array<Q, 2> unit_data{Q(1), Q(1)};
  Id compact_product(Id x, Id y) {
    if (missed || tick()) return invalid;
    if (x == arena.one) return y;
    if (y == arena.one) return x;
    const std::array<Id, 2> as{x, y};
    return arena.intern_lazy("mul", as, std::span<const Q>(unit_data.data(), 1), "", [&](size_t h) {
      return arena.insert_node(h, "mul", {x, y}, {Q(1)}, "", {true, false, false}, {}); });
  }
  Id compact_sum(Id x, Id y) {
    if (missed || tick()) return invalid;
    const std::array<Id, 2> as{x, y};
    return arena.intern_lazy("add_raw", as, std::span<const Q>(unit_data.data(), 2), "", [&](size_t h) {
      return arena.insert_node(h, "add_raw", {x, y}, {Q(1), Q(1)}, "", {true, false, false}, {}); });
  }
  struct ExponentialForm {
    Id remainder;
    std::vector<Id> numerator, denominator;
  };
  // Exact same-base log/exp cancellation inside an additive exponent. Scan
  // only its bounded scalar normal form, never the logarithm's argument DAG.
  // Integer coefficients become repeated factors under the existing degree
  // budget; a fractional coefficient or different log base remains opaque.
  ExponentialForm exponential_form(Id exponent, bool base2, size_t depth) {
    const Id normalized = exponent_normal(exponent, depth + 1); if (missed) return {};
    const Node &n = arena.nodes[normalized]; // Arena owns stable node records (NodeStore).
    const bool sum = n.op == "add" || n.op == "add_raw";
    const size_t arity = sum ? n.args.size() : 1;
    if (arity > budget.terms) { bounded("terms"); return {}; }
    ExponentialForm result{arena.one,{},{}};
    std::vector<Id> residual;
    for (size_t j = 0; j < arity; ++j) {
      if (tick()) return {};
      const Id original = sum ? n.args[j] : normalized;
      const Q scale = sum ? n.data[j] : Q(1);
      Id term = original; Q coefficient = scale;
      if (arena.nodes[term].op == "mul" && arena.nodes[term].args.size() == 1) {
        coefficient *= arena.nodes[term].data[0]; term = arena.nodes[term].args[0];
      }
      const char *logop = base2 ? "log2" : "log";
      if (base2) if (Id natural = natural_log_of_base2_term(term, coefficient); natural != invalid) {
        term = natural; logop = "log";
      }
      const auto &candidate = arena.nodes[term];
      if (candidate.op == logop && candidate.args.size() == 1 &&
          candidate.facts.finite && arena.nodes[candidate.args[0]].facts.finite &&
          arena.nodes[candidate.args[0]].facts.pos && coefficient.denominator() == 1) {
        const Q absolute = coefficient < 0 ? -coefficient : coefficient;
        if (absolute > Q(budget.degree) ||
            Q(result.numerator.size()+result.denominator.size())+absolute > Q(budget.degree))
          { bounded("degree"); return {}; }
        const Id argument = candidate.args[0];
        const size_t count = absolute.numerator().convert_to<size_t>();
        auto &factors = coefficient < 0 ? result.denominator : result.numerator;
        for (size_t k = 0; k < count; ++k) { if (tick()) return {}; factors.push_back(argument); }
      } else residual.push_back(arena.mul({arena.constant(scale),original}));
    }
    result.remainder = arena.exponential(arena.add(std::move(residual)),base2);
    return result;
  }
  // 1/log(2), the factor of every base-2 logarithm in the normal form.
  Id inverse_natural_log2() {
    if (inverse_log2 == invalid) inverse_log2 = arena.inverse_natural_log2();
    return inverse_log2;
  }
  // Rule: for finite positive factors, log(k * f_1 * ... * f_n) = log k + sum_i log f_i, with
  // log(exp z) = z, log(exp2 z) = z * ln 2 and log(2^j) = j * ln 2, all exact real identities. Only an
  // argument whose normal form is one monomial with a positive coefficient and factors each proved
  // finite and positive is split; any other argument keeps its logarithm atom. Returns the natural
  // logarithm. O(monomial degree + exponent normal forms).
  std::optional<Polynomial> logarithm_of_product(Id argument, size_t depth) {
    const Polynomial argument_polynomial = polynomial(argument, depth + 1); if (missed) return {};
    if (argument_polynomial.size() != 1) return {};
    const auto [key, coefficient] = *argument_polynomial.begin();
    if (coefficient <= 0) return {};
    for (Id f : key) {
      const Node &n = arena.nodes[f];
      const bool exponential = (n.op == "exp" || n.op == "exp2") && n.args.size() == 1 &&
                               arena.nodes[n.args[0]].facts.finite;
      if (!exponential && (!n.facts.finite || !n.facts.pos)) return {};
    }
    Polynomial p = fresh();
    const Id ln2 = alpha.representative(arena.natural_log2());
    const auto power_of_two = [](const Z &x) { return x > 0 && (x & (x - 1)) == 0; };
    const Z numerator = coefficient.numerator(), denominator = coefficient.denominator();
    if (coefficient != 1) {
      if (denominator == 1 && power_of_two(numerator))
        insert(p, {ln2}, Q(Z(boost::multiprecision::msb(numerator))));
      else if (numerator == 1 && power_of_two(denominator))
        insert(p, {ln2}, -Q(Z(boost::multiprecision::msb(denominator))));
      else insert(p, {alpha.representative(arena.logarithm(arena.constant(coefficient)))}, Q(1));
    } if (missed) return {};
    for (Id f : key) {
      if (tick()) return {};
      const Node &n = arena.nodes[f];
      if (n.op == "exp") add(p, polynomial(n.args[0], depth + 1));
      else if (n.op == "exp2") {
        Polynomial scale = fresh(); insert(scale, {ln2}, Q(1));
        add(p, multiply(polynomial(n.args[0], depth + 1), scale, depth + 1));
      } else insert(p, {alpha.representative(arena.logarithm(f))}, Q(1)); if (missed) return {};
    }
    ++arena.stats["logarithm_product_splits"];
    return p;
  }
  // The normal form of c*log2(x) is c*log(x)*(1/log 2) (logarithm_polynomial).
  // Returns log(x) and folds c into the coefficient; invalid otherwise.
  Id natural_log_of_base2_term(Id term, Q &coefficient) {
    const Node &n = arena.nodes[term];
    if (n.op != "mul" || n.args.size() != 2) return invalid;
    const Id inverse = inverse_natural_log2();
    for (unsigned i = 0; i < 2; ++i)
      if (n.args[1 - i] == inverse && arena.nodes[n.args[i]].op == "log") {
        coefficient *= n.data[0];
        return n.args[i];
      }
    return invalid;
  }
  // A logarithm of a finite positive x is keyed by the normal form of x, and
  // log2(x) is the monomial log(x)*(1/log 2), so equal arguments of either
  // shape and either base meet. Both rewrites are exact real identities. An
  // argument whose normal form leaves the bounded fragment, or does not keep
  // its proved positivity, keeps its own atom. O(normal form of x), once per
  // logarithm node and query.
  std::optional<Polynomial> logarithm_polynomial(Id root, size_t depth) {
    if (missed) return {}; const Node &n = arena.nodes[root];
    if ((n.op != "log" && n.op != "log2") || n.args.size() != 1 || !n.facts.finite) return {};
    const bool base2 = n.op == "log2";
    Id argument = n.args[0];
    {
      if (auto split = logarithm_of_product(argument, depth)) {
        if (!base2) return split;
        Polynomial inverse = fresh(); insert(inverse, {alpha.representative(inverse_natural_log2())}, Q(1));
        Polynomial product = multiply(*split, inverse, depth + 1); if (!missed) return std::move(product);
      }
    } missed = false;
    {
      const Id normalized = normal(argument, depth + 1);
      if (!missed && arena.nodes[normalized].facts.finite && arena.nodes[normalized].facts.pos) argument = normalized;
    } missed = false;
    Polynomial p = fresh();
    const Id natural = arena.logarithm(argument);
    if (natural == arena.zero) return p;
    Monomial key{alpha.representative(natural)};
    if (base2) key.push_back(alpha.representative(inverse_natural_log2()));
    std::sort(key.begin(), key.end());
    insert(p, std::move(key), Q(1));
    return p;
  }
  // Used only by exponent keys and a failed scalar comparison. This is not
  // the stored representation of every expression. No gcd/factorization.
  Fraction fraction(Id root, size_t depth) {
    if (missed || depth_check(depth)) return {invalid, invalid};
    observe(fraction_visits,root);
    if (auto it = fraction_cache.find(root); it != fraction_cache.end()) return it->second;
    if(reuse_cache)if(auto it=shared_fraction.find(root);it!=shared_fraction.end()){
      ++fraction_visits.shared_hits;fraction_cache.emplace(root,it->second);return it->second;}
    FrameGuard frame(frames, 2, root);
    const Node &n = arena.nodes[root];
    if (!n.facts.finite && !conditional_nodes.contains(root)) { fail(Miss{"nonfinite_or_undefined"}); return {invalid, invalid}; }
    Fraction result{root, arena.one};
    if (n.op == "recip") {
      if (!nonzero(n.args[0])) { fail(Miss{"denominator_nonzero"}); return {invalid, invalid}; }
      Fraction inner = fraction(n.args[0], depth + 1); if (missed) return {invalid, invalid};
      result = {inner.denominator, inner.numerator};
    } else if (n.op == "mul") {
      result = {arena.constant(n.data[0]), arena.one};
      for (Id child : n.args) {
        if (tick()) return {invalid, invalid}; auto f = fraction(child, depth + 1); if (missed) return {invalid, invalid};
        result = {compact_product(result.numerator, f.numerator),
                  compact_product(result.denominator, f.denominator)}; if (missed) return {invalid, invalid};
      }
    } else if (n.op == "add" || n.op == "add_raw") {
      result = {arena.zero, arena.one};
      for (size_t j = 0; j < n.args.size(); ++j) {
        if (tick()) return {invalid, invalid}; auto f = fraction(n.args[j], depth + 1); if (missed) return {invalid, invalid};
        Id numerator = compact_product(arena.constant(n.data[j]), f.numerator); if (missed) return {invalid, invalid};
        if (result.numerator == arena.zero) result = {numerator, f.denominator};
        else if (result.denominator == f.denominator)
          result.numerator = compact_sum(result.numerator, numerator);
        else result = {compact_sum(compact_product(result.numerator, f.denominator),
                                   compact_product(numerator, result.denominator)),
                       compact_product(result.denominator, f.denominator)}; if (missed) return {invalid, invalid};
      }
    } else if (n.op == "exp" || n.op == "exp2") {
      const bool base2 = n.op == "exp2";
      auto factors = exponential_form(n.args[0],base2,depth+1); if (missed) return {invalid, invalid};
      result = {factors.remainder,arena.one};
      for (Id factor : factors.numerator) {
        auto f = fraction(factor,depth+1); if (missed) return {invalid, invalid};
        result = {compact_product(result.numerator,f.numerator),compact_product(result.denominator,f.denominator)}; if (missed) return {invalid, invalid};
      }
      for (Id factor : factors.denominator) {
        auto f = fraction(factor,depth+1); if (missed) return {invalid, invalid};
        result = {compact_product(result.numerator,f.denominator),compact_product(result.denominator,f.numerator)}; if (missed) return {invalid, invalid};
      }
    }
    fraction_cache.emplace(root, result);computed(fraction_visits,root);
    if(reuse_cache && !shared_full){if(shared_fraction.size()<budget.shared_cached_terms)shared_fraction.emplace(root,result);else shared_full=true;}
    return result;
  }
  Id exponent_normal(Id root, size_t depth) {
    if (missed || depth_check(depth)) return invalid;
    // Canonical numerator/denominator provides common-denominator identities
    // without an unbounded all-pairs equivalence search over exponent keys.
    Fraction f = fraction(root, depth + 1); if (missed) return invalid;
    Id numerator = normal(f.numerator, depth + 1); if (missed) return invalid;
    if (f.denominator == arena.one) return numerator;
    Id denominator = normal(f.denominator, depth + 1); if (missed) return invalid;
    // The original fraction checks established this denominator is nonzero;
    // preserve that fact locally even when expansion loses positivity facts.
    if (numerator == arena.zero) return arena.zero;
    if (numerator == denominator) return arena.one;
    if (auto c = arena.value(denominator)) {
      if (*c == 0) { fail(Miss{"zero_denominator"}); return invalid; }
      return normal(arena.mul({numerator, arena.constant(Q(1) / *c)}), depth + 1);
    }
    Id inverse = arena.intern("recip", {denominator}, {}, "", {true, false, false});
    return normal(arena.mul({numerator, inverse}), depth + 1);
  }
  // A Select whose arms share a constant factor k (both k*x and k*y, or one of them and a constant):
  // (k, the Select of the unscaled arms). nullopt otherwise (and for k = 0 or 1). O(1).
  std::optional<std::pair<Q, Id>> common_arm_scale(Id root) {
    const auto &n = arena.nodes[root];
    if (n.op != "select" || n.args.size() != 3) return std::nullopt;
    const auto scale = [&](Id x) -> std::optional<Q> {
      const auto &m = arena.nodes[x];
      if (m.op == "mul" && m.data.size() == 1 && m.data[0] != 0 && m.data[0] != 1 && !m.args.empty()) return m.data[0];
      return std::nullopt;
    };
    const Id c = n.args[0], x = n.args[1], y = n.args[2];
    const auto kx = scale(x), ky = scale(y);
    const auto vx = arena.value(x), vy = arena.value(y);
    std::optional<Q> k;
    if (kx && ky) { if (*kx == *ky) k = kx; }
    else if (kx && vy) k = kx;
    else if (ky && vx) k = ky;
    if (!k) return std::nullopt;
    const auto unscaled = [&](Id z) {
      if (const auto v = arena.value(z)) return arena.constant(*v / *k);
      const auto args = arena.nodes[z].args;
      return arena.mul(args);
    };
    const Id ux = unscaled(x), uy = unscaled(y);
    // Only for arms built without -infinity: no -infinity node within the arms (Folds and Calls are not
    // entered; at most 256 nodes visited, beyond that no rule). Where a pivot is built from values that may be
    // -infinity (masked rows), the chain lemmas of the linear-reduction pattern reason about its spellings.
    {
      std::vector<Id> todo{ux, uy}; std::unordered_set<Id> seen;
      while (!todo.empty()) {
        const Id z = todo.back(); todo.pop_back();
        if (!seen.insert(z).second) continue;
        if (seen.size() > 256 || arena.neginf(z)) return std::nullopt;
        const auto &m = arena.nodes[z];
        if (m.op == "fold" || m.op == "call") continue;
        todo.insert(todo.end(), m.args.begin(), m.args.end());
      }
    }
    const Id inner = arena.select(c, ux, uy);
    if (!arena.nodes[inner].facts.finite) return std::nullopt;
    return std::pair(*k, inner);
  }
  // Rule (threshold chain as an indicator sum): for select(p, S, k) with a constant k, p a
  // comparison of a finite x with a constant (Arena::chain_region), and S whose normal form is s0 + sum_j c_j t_j
  // with every atom t_j = select(q_j, z0_j, z1_j) a constant-armed Select on a comparison q_j of the same x, or such
  // a comparison used as a number (1 where it holds), decided where p fails (Arena::decided_indicator), S has one
  // value s* there and
  //   select(p, S, k) = s0 + sum_j c_j (z0_j + (z1_j - z0_j) select(q_j, 0, 1)) + (k - s*) select(p, 0, 1);
  // for select(p, k, S) with the q_j decided where p holds, S + (k - s*) (1 - select(p, 0, 1)). Pointwise: where
  // the constant arm is taken S = s*, so the sum is k; elsewhere the added indicator is 0. A chain over
  // increasing thresholds, select(x <= t_n, select(x < t_{n-1}, ...), v_n) (the four bits of
  // cvt.rn.satfinite.e2m1, Importer::e2m1_bits), has a lower level as S at each level, all of whose thresholds
  // are passed where x passes the higher one: its normal form is v_0 + sum_i (v_i - v_{i-1}) [x passes t_i], a
  // reference's count of passed thresholds, with the same comparison nodes (so the same > / >= at each tie).
  // Only the normal form changes. Exact. O(atoms of S), once per Select and query (cached).
  // The canonical indicator select(q, 0, 1) of a Select select(q, 0, k) as above, or invalid. O(1).
  Id scaled_indicator(Id root) {
    const Node &n = arena.nodes[root];
    if (n.op != "select" || n.args.size() != 3 || n.args[1] != arena.zero) return invalid;
    const auto k = arena.value(n.args[2]);
    const Node &q = arena.nodes[n.args[0]];
    if (!k || *k == 0 || *k == 1 || q.op != "compare" || q.args.size() != 2 || !q.data.empty() ||
        (q.tag != "eq" && q.tag != "le" && q.tag != "lt") || !arena.nodes[q.args[0]].facts.finite ||
        !arena.nodes[q.args[1]].facts.finite) return invalid;
    const Id s = arena.indicator_select(n.args[0]);
    return arena.nodes[s].op == "select" ? s : invalid;
  }
  std::optional<Polynomial> threshold_chain_polynomial(Id root, size_t depth) {
    const Node &n = arena.nodes[root];
    if (n.op != "select" || n.args.size() != 3) return {};
    const Id p = n.args[0], then_arm = n.args[1], else_arm = n.args[2];
    const auto kt = arena.value(then_arm), ke = arena.value(else_arm);
    if (bool(kt) == bool(ke)) return {};
    const bool constant_else = bool(ke);
    const Id s = constant_else ? then_arm : else_arm;
    const Q k = constant_else ? *ke : *kt;
    if (arena.nodes[s].op != "select" && arena.nodes[s].op != "add" && arena.nodes[s].op != "compare") return {};
    const auto region = arena.chain_region(p, !constant_else);
    if (!region) return {};
    const Polynomial &arm = polynomial(s, depth + 1); if (missed) return {};
    Polynomial result = fresh();
    Q s_star = 0;
    bool indicator = false;
    for (const auto &[key, c] : arm) {
      if (key.empty()) { insert(result, {}, c); if (missed) return {}; s_star += c; continue; }
      if (key.size() != 1) return {};
      const auto decided = arena.decided_indicator(key[0], region->first, region->second);
      if (!decided) return {};
      indicator = true;
      s_star += c * (decided->holds ? decided->z0 : decided->z1);
      if (decided->canonical) { insert_existing(result, key, c); if (missed) return {}; continue; }
      insert(result, {}, c * decided->z0); if (missed) return {};
      if (decided->z1 != decided->z0)
        insert(result, {alpha.representative(arena.indicator_select(decided->q))}, c * (decided->z1 - decided->z0)); if (missed) return {};
    }
    if (!indicator) return {};
    const Q d = k - s_star;
    if (d != 0) {
      const Monomial own{alpha.representative(arena.indicator_select(p))};
      if (constant_else) insert(result, own, d);
      else { insert(result, {}, d); insert(result, own, -d); } if (missed) return {};
    }
    ++arena.stats["ep_threshold_chain_sums"];
    return result;
  }
  const Polynomial &polynomial(Id root, size_t depth) {
    if (missed || depth_check(depth)) return none;
    observe(poly_visits,root);
    if (auto it = cache.find(root); it != cache.end()) return it->second;
    if (auto it = shared_refs.find(root); it != shared_refs.end()) return *it->second;
    if(reuse_cache)if(auto it=shared_poly.find(root);it!=shared_poly.end()){
      if(stored_terms+it->second.size()>budget.cached_terms){sentryward::work_bounds::Hit();fail(Miss{"cached_terms"});return none;}
      stored_terms+=it->second.size();++poly_visits.shared_hits;
      shared_refs.emplace(root,&it->second);
      return it->second;
    }
    FrameGuard frame(frames, 0, root);
    const Node &n = arena.nodes[root];
    if (!n.facts.finite && !conditional_nodes.contains(root)) { fail(Miss{"nonfinite_or_undefined"}); return none; }
    Polynomial p = fresh();
    if (n.op == "const") insert(p, {}, n.data[0]);
    else if (n.op == "add" || n.op == "add_raw") {
      for (size_t j = 0; j < n.args.size(); ++j)
        { add(p, polynomial(n.args[j], depth + 1), n.data[j]); if (missed) return none; }
    } else if (n.op == "mul") {
      insert(p, {}, n.data[0]);
      for (Id child : n.args) { p = multiply(p, polynomial(child, depth + 1), depth + 1); if (missed) return none; }
    } else if (n.op == "exp" || n.op == "exp2") {
      const bool base2 = n.op == "exp2";
      auto factors = exponential_form(n.args[0],base2,depth+1); if (missed) return none;
      insert(p, factors.remainder == arena.one ? Monomial{} : Monomial{alpha.representative(factors.remainder)}, Q(1)); if (missed) return none;
      for (Id factor : factors.numerator) { p = multiply(p,polynomial(factor,depth+1),depth+1); if (missed) return none; }
      for (Id factor : factors.denominator) {
        Polynomial inverse = fresh(); insert(inverse,{alpha.representative(arena.recip(factor))},Q(1)); if (missed) return none;
        p = multiply(p,inverse,depth+1); if (missed) return none;
      }
    } else if (auto logarithm = logarithm_polynomial(root, depth); logarithm || missed) {
      if (missed) return none; p = std::move(*logarithm);
    } else if (auto chain = threshold_chain_polynomial(root, depth); chain || missed) {
      if (missed) return none; p = std::move(*chain);
    } else if (const Id indicator = scaled_indicator(root); indicator != invalid) {
      // Rule (scaled indicator): select(q, 0, k) with a constant k (not 0 or 1) and q a
      // comparison of finite operands (eq/le/lt polarity) is k * select(q, 0, 1) pointwise, so where(signbit, 8, 0)
      // meets 8 * [s != 0] (Importer::e2m1_bits, a sum term spelled select([s == 0], 0, 1) by
      // Arena::indicator_term). Only the normal form changes. Exact. O(1).
      insert(p, {alpha.representative(indicator)}, *arena.value(arena.nodes[root].args[2])); if (missed) return none;
      ++arena.stats["ep_scaled_indicators"];
    } else if (auto pulled = common_arm_scale(root)) {
      // Rule (common scale of the arms): select(c, k*x, k*y) = k*select(c, x, y), and
      // select(c, k*x, v) = k*select(c, x, v/k) (or mirrored) for constants k (not 0, 1) and v: pointwise the
      // Select takes one arm, which is k times that arm of the unscaled Select. The normal form keeps the
      // unscaled Select as the atom with coefficient k, so a pivot kept in score units and in scaled units
      // (k*select(c, m, p) and select(c, k*m, k*p)) is one atom. Only the normal form changes; the
      // expression keeps its spelling. Exact. O(1) plus the unscaled Select's constructor.
      insert(p, {}, pulled->first); if (missed) return none;
      p = multiply(p, polynomial(pulled->second, depth + 1), depth + 1); if (missed) return none;
      ++arena.stats["ep_select_common_scales"];
    } else {
      // Reciprocal is an opaque factor in the ordinary normal form. Its
      // original domain remains intact; fraction() handles crossing later.
      insert(p, {alpha.representative(root)}, Q(1));
    }
    if (missed) return none; if (stored_terms + p.size() > budget.cached_terms) { sentryward::work_bounds::Hit(); fail(Miss{"cached_terms"}); return none; }
    stored_terms += p.size();computed(poly_visits,root);
    if(reuse_cache && !shared_full && !shared_poly.contains(root)) {
      if(shared_terms+p.size()<=budget.shared_cached_terms && shared_poly.size()<budget.shared_cached_terms) {
        // Stored once, shared; this query uses it in place (shared_refs).
        shared_terms+=p.size();
        const auto &stored=shared_poly.emplace(root,std::move(p)).first->second;
        shared_refs.emplace(root,&stored);
        return stored;
      }
      else shared_full=true;
    }
    return cache.emplace(root, std::move(p)).first->second;
  }
public:
  explicit ExponentialPolynomial(Arena &arena, ExponentialPolynomialBudget b = {})
      : arena(arena), alpha(arena), budget(b), initial_nodes(arena.nodes.size()) {}
  void reset() {clear_shared();reset_query();}
  void reset_query() {
    cache.clear(); shared_refs.clear(); normal_cache.clear(); fraction_cache.clear();
    stored_terms=0; work=0; initial_nodes=arena.nodes.size(); last_failure.clear(); missed=false;
  }
  // Canonicalization is bounded; equal() starts fresh per-query budgets/caches.
  Id canonicalize(Id root) {
    last_failure.clear(); missed = false;
    { const Id result = normal(root, 0); if (!missed) return result; }
    { const Miss m = miss; missed = false;
      last_failure = m.reason; ++arena.stats[std::string("ep_decline_") + m.reason]; return root;
    }
  }
  struct Domain {
    bool supported = true;
    std::set<Id> nonzero, conditional;
    // With positive_guards: the representatives of the finite arguments g of the
    // reciprocal square roots rsqrt(g) on the non-finite path (each is defined exactly where g > 0), and
    // those rsqrt nodes themselves.
    std::set<Id> positive;
    std::vector<Id> positive_nodes;
  };
  // Bounded strict arithmetic fragment. Total subexpressions are opaque.
  // Unknown partial operators, conditional branches and partial denominators
  // decline rather than guessing their domains. positive_guards (default off): a reciprocal square root of a finite argument is a
  // guard too, recorded in `positive`.
  Domain domain(Id root, bool positive_guards = false) {
    Domain result;
    std::vector<std::pair<Id, size_t>> todo{{root, 0}};
    std::unordered_set<Id> seen;
    uint64_t visits = 0;
    while (!todo.empty()) {
      auto [id, depth] = todo.back(); todo.pop_back();
      arena.check();
      if (++visits > budget.work || depth > budget.depth) {
        if (visits > budget.work) sentryward::work_bounds::Hit(); else sentryward::work_bounds::DepthHit();
        result.supported = false; break;
      }
      if (!seen.insert(id).second) continue;
      const auto &n = arena.nodes[id];
      if (n.facts.finite) continue;
      result.conditional.insert(id);
      if (n.op == "recip" && n.args.size() == 1 && arena.nodes[n.args[0]].facts.finite) {
        result.nonzero.insert(alpha.representative(n.args[0]));
      } else if (positive_guards && n.op == "reciprocalsqrt" && n.args.size() == 1 && n.data.empty() &&
                 arena.nodes[n.args[0]].facts.finite) {
        result.positive.insert(alpha.representative(n.args[0]));
        result.positive_nodes.push_back(id);
      } else if (n.op == "add" || n.op == "add_raw" || n.op == "mul") {
        if (n.args.size() > budget.work - visits) { sentryward::work_bounds::Hit(); result.supported = false; break; }
        for (Id child : n.args) todo.emplace_back(child, depth + 1);
      } else { result.supported = false; break; }
    }
    return result;
  }
  // This proves equality as partial functions, not global definedness.
  // Conditional caches never escape into the ordinary total-value engine.
  bool equal_partial(Id left, Id right) {
    auto l = domain(left), r = domain(right);
    if (!l.supported || !r.supported || l.nonzero != r.nonzero) {
      last_failure = "partial_domain_mismatch_or_unsupported"; return false;
    }
    struct Cleanup {
      ExponentialPolynomial &ep;
      ~Cleanup() { ep.conditional_nodes.clear(); ep.conditional_nonzero.clear(); ep.reset(); }
    } cleanup{*this};
    reset();
    conditional_nodes = std::move(l.conditional);
    conditional_nodes.insert(r.conditional.begin(), r.conditional.end());
    conditional_nonzero = std::move(l.nonzero);
    bool result = equal(left, right);
    if (result) ++arena.stats["ep_partial_function_proofs"];
    return result;
  }
  bool equal(Id left, Id right) {
    Timer total(profiling?&equal_ns:nullptr);
    {Timer timer(profiling?&reset_ns:nullptr);reset_query();
      if(!reuse_cache)clear_shared();else if(shared_full){clear_shared();++shared_evictions;}}
    ++query; ++arena.stats["ep_scalar_attempts"];
    const bool memoizable = reuse_cache && !profiling && conditional_nodes.empty() && conditional_nonzero.empty();
    const uint64_t key = (uint64_t(left) << 32) | uint64_t(right);
    const uint64_t hits_before = sentryward::work_bounds::Hits(), stack_hits_before = sentryward::work_bounds::StackHits();
    bool cross = false;
    const auto remember = [&](EqualMemo entry) {
      if (!memoizable || shared_full) return;
      if (equal_memo.empty() && depth_memo.empty()) equal_memo_budget = budget;
      if (equal_memo.size() >= equal_memo_entries) equal_memo.clear();
      equal_memo.emplace(key, entry);
    };
    {
      // Rule (identical infinity constant): both sides the same infinity node are the same
      // IEEE infinity, a defined output value (e.g. a mask that stores -inf on both sides), so their outputs
      // are equal bit for bit. Only the infinity constant itself, never another non-finite node (an
      // undefined value, or a Select or sum with an infinite arm). The comparison labels a family proved
      // with it as an identity of non-finite values (comparison.cpp, equivalence_contract), so its total
      // definedness stays reported as not proven. Exact. O(1).
      if (left == right && arena.nodes[left].op == "infinity") {
        ++arena.stats["ep_infinity_identity_proofs"]; ++arena.stats["ep_scalar_proofs"]; return true;
      }
      // Even identity must not establish definedness of a nonfinite value.
      if ((!arena.nodes[left].facts.finite && !conditional_nodes.contains(left)) ||
          (!arena.nodes[right].facts.finite && !conditional_nodes.contains(right)))
        { fail(Miss{"nonfinite_or_undefined"}); goto declined; }
      if (left == right) {
        ++arena.stats["ep_identity_proofs"]; ++arena.stats["ep_scalar_proofs"]; return true;
      }
      if (memoizable) {
        if ((!equal_memo.empty() || !depth_memo.empty()) && !same_budget(equal_memo_budget, budget)) clear_memos();
        if (auto hit = depth_memo.find(key); hit != depth_memo.end()) {
          if (!stored_on_path(hit->second.chain)) {
            arena.check(); ++arena.counter(Arena::Hot::ep_equal_memo_depth_hits);
            if (hit->second.cross) ++arena.stats["ep_cross_products"];
            sentryward::work_bounds::DepthHit(hit->second.site);
            last_failure = "depth"; ++arena.stats["ep_decline_depth"]; return false;
          }
          depth_memo_frames -= hit->second.chain.size(); depth_memo.erase(hit);
        }
        if (auto hit = equal_memo.find(key); hit != equal_memo.end()) {
          arena.check();
          const EqualMemo &m = hit->second;
          if (m.outcome == EqualOutcome::bound_decline) {
            ++arena.counter(Arena::Hot::ep_equal_memo_bound_hits);
            if (m.cross) ++arena.stats["ep_cross_products"];
            sentryward::work_bounds::Hit(m.site);
            last_failure = m.reason; ++arena.stats["ep_decline_" + last_failure]; return false;
          }
          ++arena.counter(Arena::Hot::ep_equal_memo_hits);
          switch (m.outcome) {
          case EqualOutcome::polynomial_proof: ++arena.stats["ep_polynomial_proofs"]; ++arena.stats["ep_scalar_proofs"]; return true;
          case EqualOutcome::normal_form_differs: last_failure = "nonzero_normal_form"; return false;
          case EqualOutcome::fraction_proof:
            ++arena.stats["ep_cross_products"]; ++arena.stats["ep_fraction_proofs"]; ++arena.stats["ep_scalar_proofs"]; return true;
          case EqualOutcome::cross_product_differs: ++arena.stats["ep_cross_products"]; last_failure = "nonzero_cross_product"; return false;
          case EqualOutcome::bound_decline: break;
          }
        }
      }
      bool same;
      {Timer timer(profiling?&polynomial_ns:nullptr);same=polynomial(left,0)==polynomial(right,0);} if (missed) goto declined;
      if (same) {
        ++arena.stats["ep_polynomial_proofs"]; ++arena.stats["ep_scalar_proofs"]; remember({EqualOutcome::polynomial_proof}); return true;
      }
      Fraction l,r;
      {Timer timer(profiling?&fraction_ns:nullptr);l=fraction(left,0);r=fraction(right,0);} if (missed) goto declined;
      if (l.denominator == arena.one && r.denominator == arena.one) {
        last_failure = "nonzero_normal_form"; remember({EqualOutcome::normal_form_differs}); return false;
      }
      ++arena.stats["ep_cross_products"]; cross = true;
      Timer cross_timer(profiling?&cross_ns:nullptr);
      auto lp = multiply(polynomial(l.numerator, 0), polynomial(r.denominator, 0), 0); if (missed) goto declined;
      auto rp = multiply(polynomial(r.numerator, 0), polynomial(l.denominator, 0), 0); if (missed) goto declined;
      if (lp == rp) {
        ++arena.stats["ep_fraction_proofs"]; ++arena.stats["ep_scalar_proofs"]; remember({EqualOutcome::fraction_proof}); return true;
      }
      last_failure = "nonzero_cross_product"; remember({EqualOutcome::cross_product_differs}); return false;
    } declined: { const Miss m = miss; missed = false;
      last_failure = m.reason; ++arena.stats[std::string("ep_decline_") + m.reason];
      if (m.literal && sentryward::work_bounds::Hits() == hits_before + 1 &&
          sentryward::work_bounds::StackHits() == stack_hits_before)
        remember({EqualOutcome::bound_decline, cross, m.literal, m.site});
      if (m.depth && memoizable && !shared_full &&
          sentryward::work_bounds::Hits() + sentryward::work_bounds::StackHits() == hits_before + stack_hits_before + 1) {
        if (equal_memo.empty() && depth_memo.empty()) equal_memo_budget = budget;
        if (depth_memo.size() >= equal_memo_entries || depth_memo_frames + depth_chain.size() > depth_memo_frame_limit) {
          depth_memo.clear(); depth_memo_frames = 0;
        }
        if (depth_memo.try_emplace(key, DepthMemo{cross, m.site, depth_chain}).second) depth_memo_frames += depth_chain.size();
      }
      return false;
    }
  }
};
} // namespace rg
