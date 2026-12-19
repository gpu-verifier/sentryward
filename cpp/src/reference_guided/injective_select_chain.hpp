#pragma once
#include "core.hpp"
#include "input_contract.hpp"

namespace rg {
// Rule (exclusive injective select arms). A select chain
//   select(c_1, v_1, select(c_2, v_2, ... select(c_n, v_n, e)))
// whose conditions are c_i = [E + s * T[k_i] == 0] for one injective input object T (declared
// "injective" in the input contract: different elements hold different values), one expression E
// and one coefficient s != 0 shared by the arms, and pairwise distinct constant coordinate tuples
// k_i inside T's shape, has pairwise exclusive conditions: c_i and c_j together give
// T[k_i] = -E/s = T[k_j] with k_i != k_j, which injectivity excludes. At most one arm is taken,
// so the chain is the same function for every order of these arms. Each maximal run of such arms
// (one T, one E/s, distinct coordinates) is put in ascending coordinate order; other arms keep their
// place and end a run. This is the scatter form of a store loop through an index table (a later
// store replaces an earlier one at the same cell): the reference lists the stores in loop order, the
// kernel in thread/CTA order. Exact: only the declared premise is used, only where declared, and
// nothing is used when two arms might select the same element (equal coordinates end the run).
// Without the premise (or for an object not declared injective) nothing changes, so colliding
// indices stay a not-proven comparison (and a race for the synchronization check), never hidden.
// Cost: O(n log n) for a chain of n arms (condition terms are O(1) each) plus n select constructions;
// no other node is visited.
class InjectiveSelectChains {
  Arena &arena;
  const std::set<std::pair<std::string,std::string>> &injective;
  std::map<std::string,std::vector<Z>> shapes; // canonical shapes of the injective objects
  // Row injectivity (InputContract::injective_rows): per object, its declared word type's
  // bytes, the row length and distinct prefix (elements), whether the object's declared range of that type lies
  // in [0, 2^(8 e) - 1] for its layout's e-byte elements (then each word is its low element: the others are 0),
  // and its canonical layout (element bytes, shape, strides in bytes).
  struct RowRule {
    std::string type; Z word_bytes, row, distinct; bool low_element = false;
    Z element_bytes; std::vector<Z> shape, strides;
  };
  std::map<std::string, RowRule> row_rules;
  // The row and the element index of a read of a row-injective object: a read of its word type at element
  // coordinates, or (low_element) of its e-byte layout element type at the low element of a word; constant
  // coordinates inside the shape; the element inside its row's distinct prefix. Else nullopt. O(rank).
  std::optional<std::pair<Z, Z>> row_element(const std::string &object, const std::string &type,
                                              const std::vector<Id> &coordinates) const {
    const auto rule = row_rules.find(object);
    if (rule == row_rules.end() || rule->second.shape.size() != coordinates.size()) return {};
    const auto &r = rule->second;
    const bool word = type == r.type && r.element_bytes == r.word_bytes;
    const bool low = r.low_element && type.size() > 1 && (type[0] == 'u' || type[0] == 's') &&
                     type.substr(1) == Z(r.element_bytes * 8).str() && r.element_bytes < r.word_bytes;
    if (!word && !low) return {};
    Z offset = 0;
    for (size_t j = 0; j < coordinates.size(); ++j) {
      const auto c = arena.value(coordinates[j]);
      if (!c || c->denominator() != 1 || c->numerator() < 0 || c->numerator() >= r.shape[j]) return {};
      offset += c->numerator() * r.strides[j];
    }
    if (offset % r.word_bytes != 0) return {};
    const Z element = offset / r.word_bytes;
    if (element % r.row >= r.distinct) return {};
    return std::pair(element / r.row, element);
  }
  static constexpr size_t arm_limit = size_t(1) << 22;
  struct Key {
    std::string tag;
    std::vector<std::pair<Id,Q>> rest; // E/s, sorted by node
    bool operator==(const Key &) const = default;
  };
  struct Arm { Id condition = invalid, value = invalid; std::optional<Key> key; std::vector<Z> coordinates; };
  std::optional<std::pair<Key,std::vector<Z>>> classify(Id condition) {
    const auto &n = arena.nodes[condition];
    if (n.op != "compare" || n.tag != "eq" || n.args.size() != 2 || !n.data.empty()) return {};
    std::map<Id,Q> difference;
    for (size_t side = 0; side < 2; ++side)
      for (const auto &[term, coefficient] : arena.terms(n.args[side])) difference[term] += side ? -coefficient : coefficient;
    std::optional<Id> read;
    std::string read_tag;
    std::vector<Z> coordinates;
    for (const auto &[term, coefficient] : difference) {
      if (coefficient == 0) continue;
      const auto &t = arena.nodes[term];
      if (t.op != "read") continue;
      const auto split = t.tag.find('\n');
      if (split == std::string::npos) continue;
      const std::string object = t.tag.substr(0, split), type = t.tag.substr(split + 1);
      std::string row_tag;
      std::vector<Z> k;
      if (!injective.contains({object, type})) {
        // Row injectivity: one element per row key.
        const auto element = row_element(object, type, t.args);
        if (!element) continue;
        row_tag = "\n#row " + element->first.str();
        k = {element->second};
      } else {
        const auto shape = shapes.find(object);
        if (shape == shapes.end() || shape->second.size() != t.args.size()) continue;
        for (size_t j = 0; j < t.args.size(); ++j) {
          const auto c = arena.value(t.args[j]);
          if (!c || c->denominator() != 1 || c->numerator() < 0 || c->numerator() >= shape->second[j]) break;
          k.push_back(c->numerator());
        }
        if (k.size() != t.args.size()) continue;
      }
      if (read) return {}; // two candidate elements: no single exclusive key
      read = term;
      read_tag = t.tag + row_tag;
      coordinates = std::move(k);
    }
    if (!read) return {};
    const Q s = difference.at(*read);
    Key key{read_tag, {}};
    for (const auto &[term, coefficient] : difference)
      if (term != *read && coefficient != 0) key.rest.emplace_back(term, coefficient / s);
    return std::pair(std::move(key), std::move(coordinates));
  }

  // The coordinates of a read of an injective object when each lies inside its shape (a constant,
  // or a term whose interval does), else nullopt.
  std::optional<std::vector<Id>> element_coordinates(Id read) const {
    const auto &t = arena.nodes[read];
    if (t.op != "read") return {};
    const auto split = t.tag.find('\n');
    if (split == std::string::npos) return {};
    const std::string object = t.tag.substr(0, split), type = t.tag.substr(split + 1);
    if (!injective.contains({object, type})) return {};
    const auto shape = shapes.find(object);
    if (shape == shapes.end() || shape->second.size() != t.args.size()) return {};
    for (size_t j = 0; j < t.args.size(); ++j) {
      const auto &bounds = arena.nodes[t.args[j]].bounds;
      const auto c = arena.value(t.args[j]);
      const Q lower = c ? *c : bounds ? bounds->first : Q(-1), upper = c ? *c : bounds ? bounds->second : Q(-1);
      if (lower < 0 || upper >= Q(shape->second[j])) return {};
    }
    return t.args;
  }

public:
  size_t arms = 0, runs = 0, moved = 0; // of the canonical() calls since reset()
  std::set<std::string> objects;
  void reset() { arms = runs = moved = 0; objects.clear(); }
  // Rule (distinct elements of an injective object). A predicate [X == Y] or [X != Y] whose
  // difference X - Y is s * (T[k] - T[k']) for one injective input object T (declared in the input
  // contract: different elements hold different values), s != 0, and coordinate tuples k, k' inside
  // T's shape that differ on some axis by a provably nonzero amount (a nonzero constant, or a
  // difference whose interval excludes 0), is decided: T[k] != T[k'], so [X == Y] is false and
  // [X != Y] true. Exact: only the declared premise, only for elements proved distinct and in
  // range; anything else (another term in the difference, two objects, unequal coefficients,
  // coordinates that might coincide) is left undecided. O(terms of the two sides + rank).
  std::optional<bool> distinct_elements(Id predicate) {
    const auto &n = arena.nodes[predicate];
    if (n.op != "compare" || (n.tag != "eq" && n.tag != "ne") || n.args.size() != 2 || !n.data.empty())
      return {};
    const bool equal = n.tag == "eq";
    std::map<Id, Q> difference;
    for (size_t side = 0; side < 2; ++side)
      for (const auto &[term, coefficient] : arena.terms(n.args[side])) difference[term] += side ? -coefficient : coefficient;
    std::vector<std::pair<Id, Q>> terms;
    for (const auto &[term, coefficient] : difference)
      if (coefficient != 0) terms.emplace_back(term, coefficient);
    if (terms.size() != 2 || terms[0].second != -terms[1].second) return {};
    const auto &x = arena.nodes[terms[0].first], &y = arena.nodes[terms[1].first];
    if (x.tag != y.tag) return {};
    const auto k = element_coordinates(terms[0].first), l = element_coordinates(terms[1].first);
    if (!k || !l || k->size() != l->size()) return {};
    for (size_t j = 0; j < k->size(); ++j) {
      const Id gap = arena.add({(*k)[j], arena.neg((*l)[j])});
      const auto value = arena.value(gap);
      const auto &bounds = arena.nodes[gap].bounds;
      if ((value && *value != 0) || (!value && bounds && (bounds->first > 0 || bounds->second < 0)))
        return !equal;
    }
    return {};
  }
  InjectiveSelectChains(Arena &arena, const std::set<std::pair<std::string,std::string>> &premises, const J &mapping,
                        const InputContract *contract = nullptr)
      : arena(arena), injective(premises) {
    std::set<std::string> names;
    for (const auto &[object, type] : injective) names.insert(object);
    if (contract)
      for (const auto &[key, rows] : contract->injective_rows) {
        const auto &[object, type] = key;
        if (type.size() < 2 || (type[0] != 's' && type[0] != 'u')) continue;
        RowRule r{type, Z(std::stoul(type.substr(1)) / 8), rows.first, rows.second};
        if (r.word_bytes < 1) continue;
        if (const auto *rule = contract->find(object, type); rule && rule->range && rule->region.whole())
          r.low_element = rule->range->first >= 0;  // the bound against the element width is checked below
        // The canonical layout (target strides), the same on both sides or not used.
        bool consistent = true, found = false;
        for (const auto *side : {"left_inputs", "right_inputs"}) {
          if (!mapping.contains(side) || !mapping.at(side).contains("layouts")) continue;
          const auto &m = mapping.at(side);
          const auto allocations = m.value("allocations", J::object());
          for (auto it = m.at("layouts").begin(); it != m.at("layouts").end(); ++it) {
            if (!allocations.contains(it.key()) || allocations.at(it.key()) != object) continue;
            const auto &l = it.value();
            std::vector<Z> shape, strides;
            for (const auto &x : l.at("shape")) shape.push_back(jq(x).numerator());
            for (const auto &x : l.value("target_strides_bytes", l.at("source_strides_bytes"))) strides.push_back(jq(x).numerator());
            const Z bytes = jq(l.at("element_bytes")).numerator();
            if (found && (shape != r.shape || strides != r.strides || bytes != r.element_bytes)) consistent = false;
            r.shape = shape; r.strides = strides; r.element_bytes = bytes; found = true;
            if (jq(l.value("target_offset", J(0))) != 0) consistent = false;
          }
        }
        if (!found || !consistent || r.shape.size() != r.strides.size()) continue;
        if (r.element_bytes != r.word_bytes) {
          const auto *rule = contract->find(object, type);
          const Z element_bits = r.element_bytes * 8;
          r.low_element = r.low_element && r.element_bytes < r.word_bytes && element_bits <= 64 &&
                          rule->range->second < Q(pow2(element_bits.convert_to<unsigned>()));
        } else r.low_element = false;
        row_rules.emplace(object, std::move(r));
      }
    // The canonical layouts of both sides agree (the importer refuses a mismatch); a mapped
    // object's coordinates are its shared logical coordinates.
    for (const auto *side : {"left_inputs", "right_inputs"}) {
      if (!mapping.contains(side) || !mapping.at(side).contains("layouts")) continue;
      const auto &m = mapping.at(side);
      for (auto it = m.at("layouts").begin(); it != m.at("layouts").end(); ++it) {
        const auto allocations = m.value("allocations", J::object());
        if (!allocations.contains(it.key()) || !allocations.at(it.key()).is_string()) continue;
        const auto object = allocations.at(it.key()).get<std::string>();
        if (!names.contains(object)) continue;
        std::vector<Z> shape;
        for (const auto &extent : it.value().at("shape")) shape.push_back(jq(extent).numerator());
        if (auto [old, inserted] = shapes.emplace(object, shape); !inserted && old->second != shape)
          shapes.erase(old); // inconsistent: no coordinate is accepted
      }
    }
    // The same premise decides predicates inside reference body instantiation (Arena hook).
    if (!shapes.empty()) arena.injective_predicate = [this](Id predicate) { return distinct_elements(predicate); };
  }
  ~InjectiveSelectChains() { arena.injective_predicate = nullptr; }
  InjectiveSelectChains(const InjectiveSelectChains &) = delete;
  InjectiveSelectChains &operator=(const InjectiveSelectChains &) = delete;
  // Rule (one-hot masked sums of an injective key). A reference
  //   select(H <= 0, e, V)  (or select(H > 0, V, e)),  H = sum_j h_j,  V = sum_j v_j,
  // two sum reduction Calls over the same index range j in [0, n), whose instances are h_j = select(c_j, 1, 0)
  // (or c_j itself) and v_j = select(c_j, w_j, 0) with the same condition c_j, every c_j an arm condition of
  // one key [E + s * T[k_j] == 0] (classify: one injective object T, one E/s) with pairwise distinct
  // coordinates k_j, is the exclusive chain select(c_0, w_0, select(c_1, w_1, ... select(c_{n-1}, w_{n-1}, e))).
  // Exact: injectivity makes the c_j pairwise exclusive, so H = [some c_j holds] is 0 or 1. When none holds,
  // H = 0 and both are e; when c_j* holds, H = 1 > 0, V = w_j* and the chain is w_j*. This is the pull form of
  // a scatter through an index table (index_put with distinct indices) against the kernel's last-writer
  // chain. The chain is then ordered like every other chain (canonical). Cost: 2n body instantiations, n
  // at most the arm limit; nothing is enumerated for any other root.
  Id one_hot_chain(Id root) {
    if (!arena.call_instances) return root;
    const auto &n = arena.nodes[root];
    if (n.op != "select" || n.args.size() != 3) return root;
    const auto &test = arena.nodes[n.args[0]];
    if (test.op != "compare" || test.args.size() != 2 || !test.data.empty() || test.args[1] != arena.zero ||
        (test.tag != "le" && test.tag != "gt")) return root;
    const Id count = test.args[0], tail = test.tag == "le" ? n.args[1] : n.args[2],
             sum = test.tag == "le" ? n.args[2] : n.args[1];
    if (arena.nodes[count].op != "call" || arena.nodes[sum].op != "call") return root;
    const size_t limit = sentryward::work_bounds::RouteBound(arm_limit);
    const auto hs = arena.call_instances(count, limit), vs = arena.call_instances(sum, limit);
    if (!hs || !vs || hs->size() != vs->size() || hs->size() < 2) return root;
    std::vector<std::pair<Id, Id>> arms;
    std::optional<Key> key;
    std::set<std::vector<Z>> seen;
    for (size_t j = 0; j < hs->size(); ++j) {
      arena.check();
      const auto &v = arena.nodes[(*vs)[j]];
      if (v.op != "select" || v.args.size() != 3 || v.args[2] != arena.zero) return root;
      const Id condition = v.args[0];
      const auto &h = arena.nodes[(*hs)[j]];
      const bool indicator = (*hs)[j] == condition ||
          (h.op == "select" && h.args.size() == 3 && h.args[0] == condition && h.args[1] == arena.one && h.args[2] == arena.zero);
      if (!indicator) return root;
      auto arm = classify(condition);
      if (!arm || (key && !(arm->first == *key)) || !seen.insert(arm->second).second) return root;
      if (!key) key = std::move(arm->first);
      arms.emplace_back(condition, v.args[1]);
    }
    Id chain = tail;
    for (size_t j = arms.size(); j-- > 0;) chain = arena.select(arms[j].first, arms[j].second, chain);
    ++arena.stats["injective_one_hot_chains"];
    objects.insert(key->tag.substr(0, key->tag.find('\n')));
    return chain;
  }
  // Rule (an exclusive chain is the sum of its arms). A select chain
  //   select(c_1, v_1, select(c_2, v_2, ... select(c_n, v_n, 0)))  (n >= 2)
  // whose every condition is an arm condition of one key (classify: one injective object, or one row of an object
  // injective within rows, and one E/s) with pairwise distinct coordinates is sum_i select(c_i, v_i, 0): the
  // conditions are pairwise exclusive (the declared premise), so the chain is v_i where c_i holds and 0 where none
  // does, and so is the sum. This is the scatter of distinct indices over a zero-filled row (the kernel's chain of
  // stores, memory elimination's ScatterWrite) against a reference that writes it as a masked sum. Exact; nothing
  // changes unless the whole chain qualifies. O(n) classifications and n + 1 constructions.
  std::optional<Id> exclusive_sum(Id root) {
    const auto arms = exclusive_arms(root);
    if (!arms) return {};
    std::vector<Id> terms;
    for (const auto &[condition, value] : *arms) terms.push_back(arena.select(condition, value, arena.zero));
    ++arena.stats["injective_exclusive_chain_sums"];
    return arena.add(std::move(terms));
  }
  // The (condition, value) arms of such a chain, in chain order; nullopt unless the whole chain qualifies.
  std::optional<std::vector<std::pair<Id, Id>>> exclusive_arms(Id root) {
    std::vector<std::pair<Id, Id>> arms;
    std::optional<Key> key;
    std::set<std::vector<Z>> seen;
    Id tail = root;
    while (arena.nodes[tail].op == "select" && arena.nodes[tail].args.size() == 3) {
      arena.check();
      if (arms.size() >= sentryward::work_bounds::RouteBound(arm_limit)) { sentryward::work_bounds::Hit(); return {}; }
      const auto &n = arena.nodes[tail];
      auto arm = classify(n.args[0]);
      if (!arm || (key && !(arm->first == *key)) || !seen.insert(arm->second).second) return {};
      if (!key) key = std::move(arm->first);
      arms.emplace_back(n.args[0], n.args[1]);
      tail = n.args[2];
    }
    if (tail != arena.zero || arms.size() < 2) return {};
    objects.insert(key->tag.substr(0, key->tag.find('\n')));
    return arms;
  }
  // The chain at `root` with every exclusive run in ascending coordinate order; `root` itself when
  // nothing moves or the root is no select chain. A one-hot masked sum (one_hot_chain) counts as moved.
  Id canonical(Id root) {
    std::vector<Arm> chain;
    const Id start = one_hot_chain(root);
    bool changed = start != root;
    Id tail = start;
    while (arena.nodes[tail].op == "select" && arena.nodes[tail].args.size() == 3) {
      arena.check();
      if (chain.size() >= sentryward::work_bounds::RouteBound(arm_limit)) { sentryward::work_bounds::Hit(); return root; }
      const auto &n = arena.nodes[tail];
      Arm arm{n.args[0], n.args[1], {}, {}};
      if (auto key = classify(arm.condition)) { arm.key = std::move(key->first); arm.coordinates = std::move(key->second); }
      chain.push_back(std::move(arm));
      tail = n.args[2];
    }
    if (chain.size() < 2) return changed ? start : root;
    for (size_t i = 0; i < chain.size();) {
      if (!chain[i].key) { ++i; continue; }
      std::set<std::vector<Z>> seen{chain[i].coordinates};
      size_t j = i + 1;
      while (j < chain.size() && chain[j].key && *chain[j].key == *chain[i].key && seen.insert(chain[j].coordinates).second) ++j;
      if (j - i >= 2) {
        ++runs; arms += j - i;
        objects.insert(chain[i].key->tag.substr(0, chain[i].key->tag.find('\n')));
        std::vector<Id> before;
        before.reserve(j - i);
        for (size_t k = i; k < j; ++k) before.push_back(chain[k].condition);
        std::stable_sort(chain.begin() + i, chain.begin() + j,
                         [](const Arm &x, const Arm &y) { return x.coordinates < y.coordinates; });
        for (size_t k = i; k < j; ++k)
          if (chain[k].condition != before[k - i]) { changed = true; ++moved; }
      }
      i = j;
    }
    if (!changed) return root;
    Id rebuilt = tail;
    for (size_t k = chain.size(); k-- > 0;) rebuilt = arena.select(chain[k].condition, chain[k].value, rebuilt);
    return rebuilt;
  }
};
} // namespace rg
