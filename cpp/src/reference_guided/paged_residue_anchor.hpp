#pragma once
#include "checker.hpp"

namespace rg {

// Rule (residue of the reduction axis in a paged anchor).
//
// A paged reference gathers key n of a request through a page table: its body reads the table at
// `o + n div p` (o a captured parameter term, e.g. the request's first page) and the cache at the in-page
// offset `n mod p`. When the request offset is a parameter slot, those coordinates stay raw `idiv(n, p)` /
// `imod(n, p)` inside the anchor (only a literal affine dividend becomes a derived coordinate, which the
// quotient/remainder pair of CoordinateRelations already solves). The general matcher defers such coordinates
// until every slot is captured, so the axis slot n is never bound and no kernel term matches a body instance
// (e.g. every request after the first of a batched paged decode).
//
// The rule: with every slot but the reduction axis k captured, pair the anchor's nodes with a target anchor's
// structurally (through reads and Calls of the same kind, tag, arity and, for a Call, the same spec). Where the
// pattern holds `imod(slot k, p)` against an integer constant r with 0 <= r < p, the axis value is one of
// n = r + j p in [0, count). Each such n is proposed only when the anchor instantiated at it is the target
// anchor itself (the same node; a Call argument by argument, so no Call node is made for a wrong n).
//
// Exact: candidates only; every proposal still needs the complete body proof (instantiate_body + the scalar
// equality). Base first: called only when the general matcher discovered nothing for this anchor and capture,
// and the base proposals (a deferred Call capture) are kept. Cost: O(anchor pair nodes) for the walk (at most
// 64 pairs), then at most count / p instantiations per target anchor, each bounded by instantiate_body's own
// limits; all instantiations of one call count against a route bound (a hit is recorded, as for the other
// candidate budgets).
inline Checker::Captures paged_residue_captures(Checker &ch, const Spec &s, Id pat, const std::vector<Id> &cap,
                                                const std::vector<Id> &ts) {
  static constexpr size_t pair_limit = 64, candidate_limit = 128, instantiation_limit = 512;
  Arena &a = ch.arena;
  Checker::Captures out;
  if (cap.size() != s.slots || s.axis >= cap.size() || cap[s.axis] != invalid || s.count <= 0) return out;
  for (size_t k = 0; k < cap.size(); ++k) if (k != s.axis && cap[k] == invalid) return out;
  // Copies of the anchor's fields: instantiation below may grow either node store.
  const std::string pop = ch.patterns.nodes[pat].op, ptag = ch.patterns.nodes[pat].tag;
  const auto pargs = ch.patterns.nodes[pat].args;
  const auto pdata = ch.patterns.nodes[pat].data;
  const bool call = pop == "call";
  if (!call && pop != "read" && pop != "readbits" && pop != "packedbits") return out;
  const auto same_kind = [&](const std::string &op, const std::string &tag, size_t arity, const auto &data, Id x) {
    const auto &xn = a.nodes[x];
    return op == xn.op && tag == xn.tag && arity == xn.args.size() && (op != "call" || data == xn.data);
  };
  // Only an anchor that holds imod(axis, p) under its reads and Calls can propose anything (O(anchor nodes)).
  const auto is_axis_residue = [&](const auto &pp) {
    if (pp.op != "imod" || pp.args.size() != 1 || pp.data.size() != 1 || pp.data[0].denominator() != 1 ||
        pp.data[0] <= 0) return false;
    const auto &arg = ch.patterns.nodes[pp.args[0]];
    return arg.op == "slot" && arg.data.size() == 1 && arg.data[0].denominator() == 1 && arg.data[0] >= 0 &&
           arg.data[0].numerator().template convert_to<size_t>() == s.axis;
  };
  {
    bool holds = false;
    std::vector<Id> todo{pat};
    for (size_t visits = 0; !todo.empty() && !holds;) {
      if (++visits > pair_limit) return out;
      const auto &pp = ch.patterns.nodes[todo.back()]; todo.pop_back();
      if (is_axis_residue(pp)) holds = true;
      else if (pp.op == "read" || pp.op == "readbits" || pp.op == "packedbits" || pp.op == "call")
        todo.insert(todo.end(), pp.args.begin(), pp.args.end());
    }
    if (!holds) return out;
  }
  // The residue (p, r) the axis takes in target t, if the anchor pairs with t and holds imod(axis, p) at a constant.
  const auto residue = [&](Id t) -> std::optional<std::pair<Z, Z>> {
    std::optional<std::pair<Z, Z>> found;
    std::vector<std::pair<Id, Id>> todo{{pat, t}};
    size_t pairs = 0;
    while (!todo.empty()) {
      if (++pairs > pair_limit) return {};
      const auto [p, x] = todo.back(); todo.pop_back();
      const auto &pp = ch.patterns.nodes[p];
      if (is_axis_residue(pp)) {
        const auto v = a.value(x);
        const Z d = pp.data[0].numerator();
        if (!v || v->denominator() != 1 || v->numerator() < 0 || v->numerator() >= d) return {};
        if (found && *found != std::pair(d, Z(v->numerator()))) return {};
        found = std::pair(d, Z(v->numerator()));
        continue;
      }
      if ((pp.op == "read" || pp.op == "readbits" || pp.op == "packedbits" || pp.op == "call") &&
          same_kind(pp.op, pp.tag, pp.args.size(), pp.data, x))
        for (size_t j = 0; j < pp.args.size(); ++j) todo.emplace_back(pp.args[j], a.nodes[x].args[j]);
    }
    return found;
  };
  size_t instantiations = 0;
  for (Id t : ts) {
    a.check();
    if (!same_kind(pop, ptag, pargs.size(), pdata, t)) continue;
    const auto r = residue(t);
    if (!r) continue;
    const auto &[d, rest] = *r;
    if ((s.count - 1 - rest) / d + 1 > Z(candidate_limit)) continue;
    const auto targs = a.nodes[t].args;  // a copy: instantiation may grow the node store
    for (Z n = rest; n < s.count; n += d) {
      if (++instantiations > sentryward::work_bounds::RouteBound(instantiation_limit)) {
        sentryward::work_bounds::Hit();
        ++a.stats["ep_body_paged_residue_budget"];
        return out;
      }
      std::vector<Id> candidate = cap;
      candidate[s.axis] = a.constant(Q(n));
      bool same = true;
      if (call) {
        for (size_t j = 0; j < pargs.size() && same; ++j) same = ch.instantiate_body(pargs[j], candidate) == targs[j];
      } else
        same = ch.instantiate_body(pat, candidate) == t;
      ++a.stats["ep_body_paged_residue_instantiations"];
      if (!same) continue;
      if (std::find(out.begin(), out.end(), candidate) == out.end()) {
        out.push_back(std::move(candidate));
        ++a.stats["ep_body_paged_residue_captures"];
      }
    }
  }
  return out;
}

} // namespace rg
