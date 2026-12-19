#pragma once
#include "checker.hpp"
#include <set>

namespace rg {
// The NaN-decode sites of a count expression (Importer::nan_family): every (raw byte, address)
// that some instance of its Sum Folds decodes, with each Fold binder replaced by each of its
// values (Checker::substitute_strict). A count is positive exactly when one of these bytes is
// 255 (an E8M0 guard adds its own site to the sites of its other arm, so the union is exact),
// so two outputs with the same site set are NaN together. Nothing (a decline) for a Select whose
// condition is not decided by the binder values, for any other node, or beyond `budget`
// instances. O(instances x address size).
inline bool NanSites(Checker &checker, Id n, std::vector<std::pair<Id, Id>> &bound,
                     std::set<std::pair<std::string, Id>> &sites, uint64_t &budget) {
  Arena &a = checker.arena;
  const auto bind = [&](Id x) {
    for (const auto &[var, value] : bound)
      if (x != invalid && a.depends(x, var)) x = checker.substitute_strict(x, var, value);
    return x;
  };
  const auto &node = a.nodes[n];
  if (node.op == "const") return true;
  if (node.op == "e8m0_nan_flag" || node.op == "e4m3_nan_flag") {
    if (!budget--) return false;
    const auto &byte = a.nodes[node.args.at(0)];
    if (byte.op != "readbits" || byte.args.size() != 1) return false;
    const Id address = bind(byte.args[0]);
    if (address == invalid) return false;
    sites.emplace(byte.tag, address);
    return true;
  }
  if (node.op == "add" || node.op == "mul") {
    const auto args = node.args;
    for (Id x : args) if (!NanSites(checker, x, bound, sites, budget)) return false;
    return true;
  }
  if (node.op == "fold" && node.tag == "Sum" && node.args.size() == 2 && node.data.size() == 2 &&
      node.data[1].denominator() == 1) {
    const Id initial = node.args[0], body = node.args[1], var = Id(node.data[0].numerator().convert_to<uint64_t>());
    const auto count = node.data[1].numerator();
    if (!NanSites(checker, initial, bound, sites, budget)) return false;
    for (Z j = 0; j < count; ++j) {
      if (!budget) return false;
      bound.emplace_back(var, a.constant(Q(j)));
      const bool ok = NanSites(checker, body, bound, sites, budget);
      bound.pop_back();
      if (!ok) return false;
    }
    return true;
  }
  if (node.op == "select" && node.args.size() == 3) {
    const auto args = node.args;
    const Id condition = bind(args[0]);
    if (condition != a.one && condition != a.zero) return false;
    return NanSites(checker, args[condition == a.one ? 1 : 2], bound, sites, budget);
  }
  return false;
}

// Rule (mixed-radix digit pairs of a site address): for k > 0 and m > 0 with k | m (or no m),
//   c k floor(r / k) + c (r mod k) = c r,  r = x mod m (or r = x),
// since r = k floor(r / k) + (r mod k) for every real r, and (x mod m) mod k = x mod k when k | m (x - m floor(x / m)
// differs from x by a multiple of k). So an address with the terms c k idiv(imod(x, m), k) and c imod(x, k) equals
// the address with the one term c imod(x, m) instead (and c k idiv(x, k) + c imod(x, k) is c x). The pairs are merged
// until none is left: a byte address written with the digits of x mod 32 split at 16 (a reference's tensor
// layout) and one with x mod 32 as one digit (a kernel's) become the same node. A function of the value only, so equal
// addresses stay equal. Exact. O(terms^2) per merge, at most terms merges, per distinct address (memoized).
inline Id NanSiteAddress(Arena &a, Id address, std::unordered_map<Id, Id> &memo, size_t &merges) {
  if (auto it = memo.find(address); it != memo.end()) return it->second;
  if (a.nodes[address].op != "add") return memo.emplace(address, address).first->second;
  auto ts = a.terms(address);
  const auto unary = [&](Id t, const char *op) -> std::optional<std::pair<Id, Z>> {
    const auto &n = a.nodes[t];
    if (n.op != op || n.args.size() != 1 || n.data.size() != 1 || n.data[0].denominator() != 1 || n.data[0] <= 0)
      return {};
    return std::pair(n.args[0], n.data[0].numerator());
  };
  bool changed = false;
  for (bool merged = true; merged && ts.size() >= 2;) {
    merged = false;
    for (size_t i = 0; i < ts.size() && !merged; ++i) {
      const auto quotient = unary(ts[i].first, "idiv");  // c k floor(r / k)
      if (!quotient || ts[i].second.denominator() != 1) continue;
      const Z k = quotient->second;
      const Id r = quotient->first;
      Id x = r;  // r = x mod m, or r = x
      if (const auto outer = unary(r, "imod")) {
        if (modz(outer->second, k) != 0) continue;
        x = outer->first;
      }
      for (size_t j = 0; j < ts.size() && !merged; ++j) {
        if (j == i) continue;
        const auto remainder = unary(ts[j].first, "imod");  // c (x mod k)
        if (!remainder || remainder->first != x || remainder->second != k || ts[j].second == 0 ||
            ts[i].second != ts[j].second * Q(k))
          continue;
        const Q c = ts[j].second;
        ts[std::min(i, j)] = {r, c};
        ts.erase(ts.begin() + std::max(i, j));
        merged = changed = true;
        ++merges;
      }
    }
  }
  Id result = address;
  if (changed) {
    std::vector<Id> rebuilt;
    for (const auto &[t, c] : ts) rebuilt.push_back(a.mul({a.constant(c), t}));
    result = a.add(std::move(rebuilt));
    ++a.stats["nan_case_address_digit_merges"];
  }
  memo.emplace(address, result);
  return result;
}

// Whether the NaN-decode counts nl (reference) and nr (kernel) decode the same bytes: their (byte, address) site sets
// (NanSites) are equal, by node identity first (unchanged), then with every address in the digit-pair form above
// (NanSiteAddress; only when the identity sets differ). Equal site sets give equal NaN cases (the argument above).
// Writes nan_case_sites / nan_case_site_digit_merges into row. Returns (same, reason). Cost: the NanSites
// enumeration (budget: a route bound) plus O(distinct addresses x terms^2) for the digit pairs.
inline std::pair<bool, std::string> NanSitesEqual(Checker &checker, Id nl, Id nr, J &row) {
  std::set<std::pair<std::string, Id>> sl, sr;
  std::vector<std::pair<Id, Id>> bound;
  uint64_t budget = sentryward::work_bounds::RouteBound(uint64_t(1) << 22);
  if (!NanSites(checker, nl, bound, sl, budget) || !NanSites(checker, nr, bound, sr, budget))
    return {false, budget ? "decode_sites_not_enumerable"
                          : ((sentryward::work_bounds::Hit(), true) ? "decode_site_budget_exceeded" : "")};
  if (sl == sr) {
    row["nan_case_sites"] = sl.size();
    return {true, ""};
  }
  std::unordered_map<Id, Id> memo;
  size_t merges = 0;
  const auto normal = [&](const std::set<std::pair<std::string, Id>> &sites) {
    std::set<std::pair<std::string, Id>> out;
    for (const auto &[byte, address] : sites) out.emplace(byte, NanSiteAddress(checker.arena, address, memo, merges));
    return out;
  };
  if (normal(sl) == normal(sr)) {
    row["nan_case_sites"] = sl.size();
    row["nan_case_site_digit_merges"] = merges;
    ++checker.arena.stats["nan_case_digit_pair_site_proofs"];
    return {true, ""};
  }
  return {false, "different_decode_sites"};
}
}  // namespace rg
