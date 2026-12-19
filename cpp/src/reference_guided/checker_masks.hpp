#pragma once
#include "checker.hpp"

namespace rg {

inline auto Checker::admit_payload_coordinates(Id expected,Id actual) -> bool {
  if(expected==actual)return true;
  // The reduction consumer already owns bounded factor decomposition and
  // the later binder-independence check. Do not ask a whole-body equality
  // query to discard an extra ordinary input factor. This is exact root
  // factor containment, not division and not a recovered coefficient.
  const auto &e=arena.nodes[expected], &v=arena.nodes[actual];
  if(e.op=="mul" && v.op=="mul" && e.data==v.data &&
     e.args.size()<v.args.size() && v.args.size()<=16) {
    std::vector<bool> used(v.args.size(),false);bool contained=true;
    for(Id factor:e.args) {
      size_t j=0;while(j<v.args.size() && (used[j] || v.args[j]!=factor))++j;
      if(j==v.args.size()){contained=false;break;}
      used[j]=true;
    }
    if(contained) {
      bool ordinary=true;
      for(size_t j=0;j<v.args.size();++j)if(!used[j]) {
        const auto &extra=arena.nodes[v.args[j]];
        ordinary &= extra.facts.finite &&
          (extra.op=="read" || extra.op=="readbits" || extra.op=="packedbits");
      }
      if(ordinary){++arena.stats["ep_body_factor_decomposition_admissions"];return false;}
    }
  }
  const auto &wanted=payload_admission(expected), &found=payload_admission(actual);
  if(!wanted.positive_shell || !found.positive_shell)return true;
  // A different Exp/Select/Call can require genuine algebra or delayed
  // definition binding. Never classify it by looking through its ancestry.
  for(Id opaque:found.opaque)if(!wanted.opaque.contains(opaque))return true;
  for(const auto &[source,reads]:found.reads) {
    // An unrelated outside input factor cannot hide conflicting coordinates
    // of a source already constrained by this candidate. It is left for the
    // existing factor-decomposition consumer, not interpreted here.
    if(!wanted.reads.contains(source))continue;
    const auto &allowed=wanted.reads.at(source);
    for(Id read:reads)if(!allowed.contains(read)) {
      ++arena.stats["ep_body_payload_admission_rejections"];
      return false;
    }
  }
  return true;
}

// The literal that "condition != 0 is `nonzero`" establishes: for a 0/1 condition c the literal
// (c, nonzero); for [y == 0] or [y != 0] of a 0/1 value y the literal on y itself. O(1).
inline auto Checker::mask_literal(Id condition, bool nonzero) -> std::optional<MaskLiteral> {
  const auto &c = arena.nodes[condition];
  if (c.op == "compare" && c.args.size() == 2 && c.data.empty() && (c.tag == "eq" || c.tag == "ne")) {
    for (unsigned side = 0; side != 2; ++side)
      if (c.args[1 - side] == arena.zero && arena.boolean_node(c.args[side]))
        return MaskLiteral{c.args[side], (c.tag == "ne") == nonzero};
  }
  if (arena.boolean_node(condition)) return MaskLiteral{condition, nonzero};
  return {};
}

// The truth of `c != 0` where `lit` holds: 1, 0, or -1 (open). The same literal, the literal of
// a 0/1 value whose [y == 0]/[y != 0] form c is, or (lit true) a literal implied by lit or whose
// complement lit implies (Arena::boolean_implies: a factor of a product of predicates, or a
// bounds-excluded end of an integer). Sufficient, not complete. O(factors).
inline auto Checker::decide_under(Id c, const MaskLiteral &lit) -> int {
  if (c == lit.node) return lit.truth;
  const auto lc = mask_literal(c, true);  // c != 0 exactly when lc->node == lc->truth
  if (!lc) return -1;
  if (lc->node == lit.node) return lc->truth == lit.truth;
  if (!lit.truth) return -1;
  if (arena.boolean_implies(lit.node, lc->node)) return lc->truth;
  const auto &q = arena.nodes[lc->node];
  if (q.op == "compare" && q.args.size() == 2 && q.data.empty() &&
      arena.nodes[q.args[0]].facts.finite && arena.nodes[q.args[1]].facts.finite) {
    const Id complement = arena.compare(Arena::complement_comparison(q.tag), q.args[0], q.args[1]);
    if (arena.boolean_implies(lit.node, complement)) return !lc->truth;
  }
  return -1;
}

inline auto Checker::resolve_under(Id x, const MaskLiteral &lit, bool coordinate, size_t &work, bool &failed, bool deep) -> Id {
  if (failed) return x;
  const auto key = std::tuple(x, lit.node, lit.truth, coordinate, deep);
  if (auto it = mask_resolution_cache.find(key); it != mask_resolution_cache.end()) return it->second;
  if (++work > sentryward::work_bounds::RouteBound(mask_resolution_limit)) { sentryward::work_bounds::Hit(); failed = true; return x; }
  arena.check();
  const std::string op = arena.nodes[x].op, tag = arena.nodes[x].tag;
  const auto args = arena.nodes[x].args;
  const auto data = arena.nodes[x].data;
  Id result = x;
  if (x == lit.node) result = lit.truth ? arena.one : arena.zero;
  else if (args.empty() || op == "call" || op == "certified_state" || (op == "max" && !coordinate)) result = x;
  else if (op == "select" && args.size() == 3) {
    // deep: the condition is rebuilt as well (a test on a value the literal decides inside it, e.g. the
    // sign of a nibble of a byte that is zeroed for an invalid token); it equals the original where lit holds.
    const Id condition = deep ? resolve_under(args[0], lit, coordinate, work, failed, deep) : args[0];
    const int truth = decide_under(condition, lit);
    if (truth >= 0) result = resolve_under(args[truth ? 1 : 2], lit, coordinate, work, failed, deep);
    else {
      const Id yes = resolve_under(args[1], lit, coordinate, work, failed, deep);
      const Id no = resolve_under(args[2], lit, coordinate, work, failed, deep);
      if (condition != args[0] || yes != args[1] || no != args[2]) result = arena.select(condition, yes, no);
    }
  } else if (op == "compare" && decide_under(x, lit) >= 0) {
    result = decide_under(x, lit) ? arena.one : arena.zero;
  } else if (op == "fold" && args.size() == 2 && data.size() == 2 && data[0].denominator() == 1 &&
             data[0] >= 0 && data[0] < Q(arena.nodes.size()) &&
             arena.depends(lit.node, data[0].numerator().convert_to<Id>())) {
    result = x;
  } else {
    const bool inner = coordinate || op == "read" || op == "readbits" || op == "packedbits";
    std::vector<Id> rebuilt; bool changed = false;
    for (Id y : args) { rebuilt.push_back(resolve_under(y, lit, inner, work, failed, deep)); changed |= rebuilt.back() != y; }
    if (changed && !failed) {
      if (op == "readbits" || op == "packedbits") {
        const auto &bounds = arena.nodes[x].bounds;
        if (data.empty() || data[0].denominator() != 1 || data[0] <= 0 || data[0] > 64 || !bounds ||
            bounds->first != 0 || bounds->second != Q(pow2(data[0].numerator().convert_to<unsigned>()) - 1))
          failed = true;
        else result = arena.intern(op, rebuilt, data, tag, {true, false, true}, bounds);
      } else if (op == "read") {
        const auto newline = tag.find('\n');
        if (newline == std::string::npos || !tag.substr(newline + 1).starts_with("real") || arena.nodes[x].bounds)
          failed = true;
        else result = arena.intern("read", rebuilt, data, tag, {true, false, false}, {});
      } else if (deep && op == "word" && rebuilt.size() == 1 && data.size() == 1 && data[0].denominator() == 1 &&
                 data[0] > 0 && data[0] <= 64) {
        // A word is its operand modulo 2^w: an integer in [0, 2^w - 1] for any integer operand.
        const unsigned width = data[0].numerator().convert_to<unsigned>();
        const auto v = arena.value(rebuilt[0]);
        result = v && v->denominator() == 1 ? arena.constant(Q(modz(v->numerator(), pow2(width))))
               : arena.intern("word", rebuilt, data, tag, {arena.nodes[rebuilt[0]].facts.finite, false, true},
                          std::pair(Q(0), Q(pow2(width) - 1)));
      } else {
        result = reapply(x, rebuilt, /*strict=*/true);
        if (result == invalid) { failed = true; result = x; }
      }
    }
  }
  if (!failed) mask_resolution_cache.emplace(key, result);
  return result;
}

// Rule (mask resolution): a finite product with a zero-armed factor Z = select(c, X, 0) (or
// select(c, 0, X)) equals the product in which Z's arm X and every other factor are rebuilt where
// Z's literal holds (resolve_under). Where the literal holds every rebuilt factor equals its
// original; elsewhere Z is 0 and every factor is finite (checked on the rebuilt ones), so both
// products are 0. The first such factor (in the product's order) is kept as the mask; the others
// are ordinary factors (one of them may resolve to its arm). Returns n itself when nothing changes
// or the rebuild declines. Cost: the rebuilt nodes, memoized across terms (mask_resolution_cache).
inline auto Checker::mask_resolved(Id n) -> Id {
  const auto &node = arena.nodes[n];
  if (node.op != "mul" || node.data.size() != 1 || !node.facts.finite || node.args.size() > 16) return n;
  const auto factors = node.args;
  const Q scalar = node.data[0];
  size_t keeper = factors.size(); std::optional<MaskLiteral> lit;
  for (size_t j = 0; j < factors.size() && keeper == factors.size(); ++j) {
    const auto &f = arena.nodes[factors[j]];
    if (f.op != "select" || f.args.size() != 3 || (f.args[1] != arena.zero && f.args[2] != arena.zero)) continue;
    lit = mask_literal(f.args[0], f.args[2] == arena.zero);
    if (lit) keeper = j;
  }
  if (!lit) return n;
  size_t work = 0; bool failed = false;
  std::vector<Id> rebuilt{arena.constant(scalar)};
  for (size_t j = 0; j < factors.size(); ++j) {
    if (j == keeper) {
      const auto s = arena.nodes[factors[j]].args;
      const bool first = s[2] == arena.zero;
      const Id arm = resolve_under(s[first ? 1 : 2], *lit, false, work, failed);
      rebuilt.push_back(arm == s[first ? 1 : 2] ? factors[j] : arena.select(s[0], first ? arm : arena.zero, first ? arena.zero : arm));
    } else rebuilt.push_back(resolve_under(factors[j], *lit, false, work, failed));
    if (failed || !arena.nodes[rebuilt.back()].facts.finite) return n;
  }
  const Id result = arena.mul(std::move(rebuilt));
  if (result != n) ++arena.stats["mask_resolved_products"];
  return arena.nodes[result].facts.finite ? result : n;
}

inline auto Checker::masked_exponential_term(Id root) -> std::optional<MaskedExponentialTerm> {
  if (!arena.nodes[root].facts.finite) return {};
  Id predicate = arena.one;
  std::vector<Id> exponent, residual{arena.one}, todo{root};
  std::optional<bool> base2;
  size_t work = 0;
  while (!todo.empty()) {
    Id id = todo.back(); todo.pop_back();
    if (++work > 24) return {};
    const auto &node = arena.nodes[id];
    if (!node.facts.finite) return {};
    if (node.op == "mul" && node.data.size() == 1 && node.args.size() <= 8) {
      const auto factors = node.args;
      const Q scalar = node.data[0];
      residual.push_back(arena.constant(scalar));
      todo.insert(todo.end(), factors.begin(), factors.end());
    } else if (node.op == "select" && node.args.size() == 3 &&
               (node.args[1] == arena.zero || node.args[2] == arena.zero)) {
      const auto branches = node.args;
      Id condition = branches[0];
      if (branches[1] == arena.zero) condition = arena.compare("eq", condition, arena.zero);
      else if (arena.boolean_node(condition)) {
        // A numeric condition proved 0/1-valued (e.g. a product of predicates, or 1 - P with P a
        // product of predicates) selects exactly when [c != 0]; compare() gives that predicate its
        // canonical comparison form, as a comparison condition already has. Matching only.
        const Id truth = arena.compare("ne", condition, arena.zero);
        if (truth != condition) ++arena.stats["masked_boolean_condition_canonicalizations"];
        condition = truth;
      }
      // Two masks of one term are one predicate when equal, or equal in their local index forms (exact).
      if (predicate != arena.one && !scalar.alpha.equal(predicate, condition) &&
          local_index_form(predicate) != local_index_form(condition)) return {};
      predicate = condition;
      Id value = branches[branches[1] == arena.zero ? 2 : 1];
      // Only one mask layer per factor. Its numerical child is not searched
      // for another condition; otherwise this would become path expansion.
      if (arena.nodes[value].op == "select") return {};
      todo.push_back(value);
    } else if ((node.op == "exp" || node.op == "exp2") && node.args.size() == 1 &&
               arena.nodes[node.args[0]].facts.finite) {
      bool binary = node.op == "exp2";
      if (base2 && *base2 != binary) return {};
      base2 = binary;
      exponent.push_back(node.args[0]);
    } else residual.push_back(id);
  }
  if (!base2 || exponent.empty()) return {};
  return MaskedExponentialTerm{predicate, arena.add(exponent), arena.mul(residual), *base2};
}

// x with each node of `replace` substituted everywhere (DAG walk, memoized), parents rebuilt by their
// constructors (reapply) so constant operands fold; a word of a constant is that constant modulo
// 2^width, and 2^k of an integer constant |k| <= 64 is that rational. At most 4096 distinct nodes,
// else invalid. Exact (substitution).
inline auto Checker::substitute_nodes(Id x, const std::unordered_map<Id, Id> &replace) -> Id {
  std::unordered_map<Id, Id> memo;
  std::vector<std::pair<Id, bool>> todo{{x, false}};
  while (!todo.empty()) {
    arena.check();
    auto [id, ready] = todo.back(); todo.pop_back();
    if (memo.contains(id)) continue;
    if (memo.size() > 4096) return invalid;
    if (auto it = replace.find(id); it != replace.end()) { memo.emplace(id, it->second); continue; }
    const auto args = arena.nodes[id].args;
    if (args.empty() || arena.nodes[id].op == "fold") { memo.emplace(id, id); continue; }
    if (!ready) {
      todo.emplace_back(id, true);
      for (Id y : args) if (!memo.contains(y)) todo.emplace_back(y, false);
      continue;
    }
    std::vector<Id> xs; bool changed = false;
    for (Id y : args) { xs.push_back(memo.at(y)); changed = changed || xs.back() != y; }
    Id out = id;
    if (changed) {
      const auto &n = arena.nodes[id];
      const auto v = xs.size() == 1 ? arena.value(xs[0]) : std::nullopt;
      if (n.op == "word" && n.data.size() == 1 && v && v->denominator() == 1)
        out = arena.constant(Q(modz(v->numerator(), pow2(n.data[0].numerator().convert_to<unsigned>()))));
      else if (n.op == "exp2" && v && v->denominator() == 1 && boost::multiprecision::abs(v->numerator()) <= 64) {
        const unsigned k = boost::multiprecision::abs(v->numerator()).convert_to<unsigned>();
        out = arena.constant(v->numerator() >= 0 ? Q(pow2(k)) : Q(Z(1), pow2(k)));
      } else out = reapply(id, xs);
    }
    memo.emplace(id, out);
  }
  return memo.at(x);
}

// Whether a readbits leaf that byte_cases_equal_uncached accepts as its byte (at most 8 bits, bounds
// inside [0, 2^w - 1]) occurs in the DAG of root outside Fold bodies (the nodes that function's walk
// enters: a Fold is not entered, an accepted leaf is not entered). A function of immutable nodes,
// memoized per node (byte_leaf_marks: 0 unknown, 1 absent, 2 present); children have smaller ids than
// their parents, so the walk is a post-order DFS of a DAG. O(1) per repeated query; each node is decided
// once, O(nodes + edges) in all.
inline auto Checker::byte_leaf_below(Id root) -> bool {
  if (byte_leaf_marks.size() < arena.nodes.size()) byte_leaf_marks.resize(arena.nodes.size(), 0);
  if (byte_leaf_marks[root]) return byte_leaf_marks[root] == 2;
  const auto accepted = [&](const Node &n) {
    return n.op == "readbits" && n.data.size() == 1 && n.data[0] >= 1 && n.data[0] <= 8 && n.bounds &&
           n.bounds->first >= 0 && n.bounds->second <= Q(pow2(n.data[0].numerator().convert_to<unsigned>()) - 1);
  };
  std::vector<std::pair<Id, size_t>> stack{{root, 0}};
  size_t steps = 0;
  while (!stack.empty()) {
    if ((++steps & 1023) == 0) arena.check();
    const Id id = stack.back().first;
    size_t &next = stack.back().second;
    const Node &n = arena.nodes[id];
    if (next == 0 && (accepted(n) || n.op == "fold")) {
      byte_leaf_marks[id] = n.op == "fold" ? 1 : 2; stack.pop_back(); continue;
    }
    bool present = false, pending = false;
    for (; next < n.args.size(); ++next) {
      const auto mark = byte_leaf_marks[n.args[next]];
      if (mark == 2) { present = true; break; }
      if (mark == 0) { pending = true; break; }
    }
    if (pending) { const Id child = n.args[next]; stack.emplace_back(child, 0); continue; }
    byte_leaf_marks[id] = present ? 2 : 1;
    stack.pop_back();
  }
  return byte_leaf_marks[root] == 2;
}

inline auto Checker::byte_cases_equal(Id x, Id y) -> bool {
  if (!arena.nodes[x].facts.finite || !arena.nodes[y].facts.finite) return false;
  const auto key = std::pair(x, y);
  if (auto it = byte_case_cache.find(key); it != byte_case_cache.end()) return it->second;
  // Neither value holds an accepted byte leaf: byte_cases_equal_uncached ends with byte == invalid (or
  // at its node bound first), false either way; its walk creates no node. Same result, O(1) when known.
  if (!byte_leaf_below(x) && !byte_leaf_below(y)) { ++arena.counter(Arena::Hot::byte_case_no_leaf_rejections); return false; }
  const bool result = byte_cases_equal_uncached(x, y);
  byte_case_cache.emplace(key, result);
  return result;
}

// Rule (cases of a few stored bits): x and y read several stored bytes, but each byte only
// through integer bit fields of exact packings: a node has a bit form when it is a stored byte R (readbits of at most
// 8 bits with bounds inside [0, 2^w - 1]: bit i is R's bit i), a nonnegative integer constant, a sum of such forms with
// coefficients 2^s > 0 (and a nonnegative constant term) whose shifted bits do not overlap, 2^s times one form,
// idiv / imod by 2^k, word(_, W), extractbits(_, l, c) or constant_bit_mask(_, m, W) of one form. Each is then the
// integer sum_i 2^i bit_i with every bit_i a constant or one stored bit (no carry can occur: the shifted bits are
// disjoint and every operand is a nonnegative integer; floor quotients, remainders, truncations and masks of such
// integers select bits). A form node with a parent that has none (or a root) is maximal; every path from a root to a
// stored byte meets one, so x and y depend on the bytes only through the maximal nodes' values, which depend only on
// the stored bits U they hold. For every assignment of U (at most 2^8, the byte rule's 256 cases) and of at most two
// byte-free Select conditions, each maximal node is replaced by its value (Checker::substitute_nodes) and the two
// sides must be equal by the scalar engine. Exact: every input assigns U some value, and there both sides equal their
// substituted forms. Work: one DAG walk of at most 4096 nodes, one form per node (at most 64 bit positions), then at
// most 1024 substitutions and scalar equalities. Used only where x and y read more than one stored byte (the byte
// rule below keeps every one-byte case), however few of them the maximal nodes then hold.
inline auto Checker::bit_cases_equal(Id x, Id y, const std::vector<Id> &order, const std::vector<Id> &conditions) -> bool {
  struct Bit { Id byte = invalid; unsigned index = 0; bool one = false; };  // byte invalid: the constant `one`
  using Form = std::vector<Bit>;  // bit positions 0.., higher bits zero
  constexpr size_t width = 64;
  std::unordered_map<Id, std::optional<Form>> forms;
  const auto stored_byte = [&](const Node &n) {
    return n.op == "readbits" && n.data.size() == 1 && n.data[0] >= 1 && n.data[0] <= 8 && n.bounds &&
           n.bounds->first >= 0 && n.bounds->second <= Q(pow2(n.data[0].numerator().convert_to<unsigned>()) - 1);
  };
  const auto power = [](const Q &q) -> std::optional<unsigned> {
    if (q.denominator() != 1 || q <= 0) return {};
    const Z z = q.numerator();
    if ((z & (z - 1)) != 0 || boost::multiprecision::msb(z) >= width) return {};
    return unsigned(boost::multiprecision::msb(z));
  };
  const auto constant_form = [&](const Q &q) -> std::optional<Form> {
    if (q.denominator() != 1 || q < 0 || q >= Q(pow2(unsigned(width)))) return {};
    const Z z = q.numerator();
    Form f;
    for (unsigned i = 0; i < width && (z >> i) != 0; ++i) f.push_back({invalid, 0, ((z >> i) & 1) != 0});
    return f;
  };
  const auto zero_bit = [](const Bit &b) { return b.byte == invalid && !b.one; };
  // Postorder over `order` (children before parents, as collected below).
  for (Id id : order) {
    const auto &n = arena.nodes[id];
    std::optional<Form> f;
    const auto child = [&](Id c) -> const std::optional<Form> & {
      static const std::optional<Form> none;
      auto it = forms.find(c);
      return it == forms.end() ? none : it->second;
    };
    if (stored_byte(n)) {
      Form g;
      for (unsigned i = 0; i < n.data[0].numerator().convert_to<unsigned>(); ++i) g.push_back({id, i, false});
      f = std::move(g);
    } else if (auto v = arena.value(id)) f = constant_form(*v);
    else if ((n.op == "add" || n.op == "add_raw") && n.args.size() == n.data.size() && n.facts.finite) {
      Form g(width);
      bool ok = true;
      for (size_t j = 0; j < n.args.size() && ok; ++j) {
        std::optional<Form> term;
        unsigned shift = 0;
        if (n.args[j] == arena.one) term = constant_form(n.data[j]);
        else if (const auto s = power(n.data[j]); s && child(n.args[j])) { term = child(n.args[j]); shift = *s; }
        if (!term) { ok = false; break; }
        for (size_t i = 0; i < term->size() && ok; ++i) {
          if (zero_bit((*term)[i])) continue;
          if (i + shift >= width || !zero_bit(g[i + shift])) { ok = false; break; }  // overlap: a carry may occur
          g[i + shift] = (*term)[i];
        }
      }
      if (ok) f = std::move(g);
    } else if (n.op == "mul" && n.args.size() == 1 && n.data.size() == 1 && child(n.args[0])) {
      if (const auto s = power(n.data[0])) {
        Form g(*s, Bit{});
        for (const Bit &b : *child(n.args[0])) g.push_back(b);
        if (g.size() <= width || std::all_of(g.begin() + width, g.end(), zero_bit)) { g.resize(std::min(g.size(), width)); f = std::move(g); }
      }
    } else if ((n.op == "idiv" || n.op == "imod") && n.args.size() == 1 && n.data.size() == 1 && child(n.args[0])) {
      if (const auto k = power(n.data[0])) {
        const Form &c = *child(n.args[0]);
        f = n.op == "idiv" ? Form(c.begin() + std::min<size_t>(*k, c.size()), c.end())
                           : Form(c.begin(), c.begin() + std::min<size_t>(*k, c.size()));
      }
    } else if (n.op == "word" && n.args.size() == 1 && n.data.size() == 1 && n.data[0].denominator() == 1 &&
               n.data[0] > 0 && child(n.args[0])) {
      const Form &c = *child(n.args[0]);
      const size_t w = n.data[0] < Q(int(width)) ? n.data[0].numerator().convert_to<size_t>() : width;
      f = Form(c.begin(), c.begin() + std::min(w, c.size()));
    } else if (n.op == "extractbits" && n.args.size() == 1 && n.data.size() == 2 && n.data[0].denominator() == 1 &&
               n.data[1].denominator() == 1 && n.data[0] >= 0 && n.data[1] > 0 && n.data[0] < Q(int(width)) &&
               child(n.args[0])) {
      const Form &c = *child(n.args[0]);
      const size_t lo = std::min(n.data[0].numerator().convert_to<size_t>(), c.size());
      const size_t count = n.data[1] < Q(int(width)) ? n.data[1].numerator().convert_to<size_t>() : width;
      f = Form(c.begin() + lo, c.begin() + std::min(c.size(), lo + count));
    } else if (n.op == "constant_bit_mask" && n.args.size() == 1 && n.data.size() == 2 && n.data[0].denominator() == 1 &&
               n.data[0] >= 0 && n.data[1].denominator() == 1 && n.data[1] > 0 && child(n.args[0])) {
      const Form &c = *child(n.args[0]);
      const Z mask = n.data[0].numerator();
      const size_t w = n.data[1] < Q(int(width)) ? n.data[1].numerator().convert_to<size_t>() : width;
      Form g;
      for (size_t i = 0; i < std::min(w, c.size()); ++i) g.push_back(((mask >> i) & 1) != 0 ? c[i] : Bit{});
      f = std::move(g);
    }
    forms.emplace(id, std::move(f));
  }
  // Maximal form nodes: roots, or nodes with a parent without a form.
  std::unordered_set<Id> maximal;
  for (Id root : {x, y}) if (forms.at(root)) maximal.insert(root);
  for (Id id : order) {
    if (forms.at(id)) continue;
    const auto &n = arena.nodes[id];
    if (n.op == "fold") continue;
    for (Id c : n.args) if (auto it = forms.find(c); it != forms.end() && it->second) maximal.insert(c);
  }
  std::vector<std::pair<Id, unsigned>> bits;  // the stored bits U
  std::set<Id> bytes;
  std::vector<Id> substituted;
  for (Id m : maximal) {
    bool any = false;
    for (const Bit &b : *forms.at(m))
      if (b.byte != invalid) {
        any = true; bytes.insert(b.byte);
        if (std::find(bits.begin(), bits.end(), std::pair(b.byte, b.index)) == bits.end()) bits.emplace_back(b.byte, b.index);
      }
    if (any) substituted.push_back(m);
  }
  if (bits.empty() || bits.size() > 8) return false;
  // Byte-free Select conditions: decided by cases (at most two), as in the byte rule.
  std::vector<Id> guards;
  for (Id c : conditions) {
    bool holds = false;
    std::unordered_set<Id> visited; std::vector<Id> stack{c};
    while (!stack.empty() && !holds) {
      const Id id = stack.back(); stack.pop_back();
      if (bytes.contains(id)) holds = true;
      else if (visited.insert(id).second) {
        if (visited.size() > 512) holds = true;
        else stack.insert(stack.end(), arena.nodes[id].args.begin(), arena.nodes[id].args.end());
      }
    }
    if (!holds) guards.push_back(c);
  }
  if (guards.size() > 2) return false;
  std::sort(substituted.begin(), substituted.end());
  for (unsigned g = 0; g < (1u << guards.size()); ++g)
    for (unsigned assignment = 0; assignment < (1u << bits.size()); ++assignment) {
      arena.check();
      std::unordered_map<Id, Id> replace;
      for (Id m : substituted) {
        Z value = 0;
        const Form &f = *forms.at(m);
        for (size_t i = 0; i < f.size(); ++i) {
          bool bit = f[i].one;
          if (f[i].byte != invalid) {
            const size_t k = size_t(std::find(bits.begin(), bits.end(), std::pair(f[i].byte, f[i].index)) - bits.begin());
            bit = ((assignment >> k) & 1) != 0;
          }
          if (bit) value += pow2(unsigned(i));
        }
        replace.emplace(m, arena.constant(Q(value)));
      }
      for (size_t j = 0; j < guards.size(); ++j) replace.emplace(guards[j], (g >> j) & 1 ? arena.one : arena.zero);
      Id xv = substitute_nodes(x, replace), yv = substitute_nodes(y, replace);
      if (xv == invalid || yv == invalid) return false;
      // 2^k of an integer constant k is that rational for every k the binary formats reach (|k| <= 1100), not only
      // the |k| <= 64 that substitute_nodes folds: a bf16 or f32 bit pattern's exponent field minus its bias. Exact.
      for (Id *side : {&xv, &yv}) {
        std::unordered_map<Id, Id> powers;
        std::unordered_set<Id> visited; std::vector<Id> stack{*side};
        while (!stack.empty()) {
          const Id id = stack.back(); stack.pop_back();
          if (!visited.insert(id).second || visited.size() > 4096) continue;
          const auto &n = arena.nodes[id];
          if (n.op == "fold") continue;
          if (n.op == "exp2" && n.args.size() == 1)
            if (const auto k = arena.value(n.args[0]); k && k->denominator() == 1 && boost::multiprecision::abs(k->numerator()) <= 1100) {
              const unsigned e = boost::multiprecision::abs(k->numerator()).convert_to<unsigned>();
              powers.emplace(id, arena.constant(k->numerator() >= 0 ? Q(pow2(e)) : Q(Z(1), pow2(e))));
              continue;
            }
          stack.insert(stack.end(), n.args.begin(), n.args.end());
        }
        if (!powers.empty()) *side = substitute_nodes(*side, powers);
        if (*side == invalid) return false;
      }
      try { if (xv != yv && !scalar.equal(xv, yv)) return false; } catch (const Unsupported &) { return false; }
    }
  ++arena.stats["bit_case_equalities"];
  return true;
}

inline auto Checker::byte_cases_equal_uncached(Id x, Id y) -> bool {
  Id byte = invalid;
  bool several = false;
  std::vector<Id> conditions, order;
  std::unordered_set<Id> seen; std::vector<std::pair<Id, bool>> walk{{x, false}, {y, false}};
  // Postorder (children first) for the bit forms of several bytes; the one-byte rule reads the same node set.
  while (!walk.empty()) {
    const auto [id, ready] = walk.back(); walk.pop_back();
    if (ready) { order.push_back(id); continue; }
    if (!seen.insert(id).second) continue;
    if (seen.size() > 4096) return false;
    const auto &n = arena.nodes[id];
    walk.emplace_back(id, true);
    if (n.op == "readbits" && n.data.size() == 1 && n.data[0] >= 1 && n.data[0] <= 8 && n.bounds &&
        n.bounds->first >= 0 && n.bounds->second <= Q(pow2(n.data[0].numerator().convert_to<unsigned>()) - 1)) {
      if (byte != invalid && byte != id) several = true;
      if (byte == invalid) byte = id;
      continue;
    }
    if (n.op == "fold") continue;
    if (n.op == "select" && n.args.size() == 3 && arena.nodes[n.args[0]].op == "compare" &&
        std::find(conditions.begin(), conditions.end(), n.args[0]) == conditions.end())
      conditions.push_back(n.args[0]);
    for (Id c : n.args) if (!seen.contains(c)) walk.emplace_back(c, false);
  }
  if (several) return bit_cases_equal(x, y, order, conditions);
  if (byte == invalid) return false;
  std::vector<Id> guards;
  const auto holds_byte = [&](Id root) {  // whether `byte` occurs in root (at most 512 nodes; beyond: assume it does)
    std::unordered_set<Id> visited; std::vector<Id> stack{root};
    while (!stack.empty()) {
      const Id id = stack.back(); stack.pop_back();
      if (id == byte) return true;
      if (!visited.insert(id).second) continue;
      if (visited.size() > 512) return true;
      stack.insert(stack.end(), arena.nodes[id].args.begin(), arena.nodes[id].args.end());
    }
    return false;
  };
  for (Id c : conditions) if (!holds_byte(c)) guards.push_back(c);
  if (guards.size() > 2) return false;
  // Only the values the byte takes: its Arena bounds (inside [0, 2^width - 1], checked above), so no
  // substituted node is built at a value the byte never has.
  const auto &byte_bounds = *arena.nodes[byte].bounds;
  const Z lo = -floorz(-byte_bounds.first.numerator(), byte_bounds.first.denominator());
  const Z hi = floorz(byte_bounds.second.numerator(), byte_bounds.second.denominator());
  if (lo > hi) return false;
  const unsigned first = lo.convert_to<unsigned>(), last = hi.convert_to<unsigned>();
  for (unsigned g = 0; g < (1u << guards.size()); ++g)
    for (unsigned v = first; v <= last; ++v) {
      std::unordered_map<Id, Id> replace{{byte, arena.constant(Q(v))}};
      for (size_t j = 0; j < guards.size(); ++j) replace.emplace(guards[j], (g >> j) & 1 ? arena.one : arena.zero);
      const Id xv = substitute_nodes(x, replace), yv = substitute_nodes(y, replace);
      if (xv == invalid || yv == invalid) return false;
      try { if (xv != yv && !scalar.equal(xv, yv)) return false; } catch (const Unsupported &) { return false; }
    }
  ++arena.stats["byte_case_equalities"];
  return true;
}

inline auto Checker::output_coordinate_guard(Id x) -> std::optional<CoordinateGuard> {
  const auto &n = arena.nodes[x];
  const std::vector<Id> factors = n.op == "mul" ? n.args : std::vector<Id>{x};
  for (Id f : factors) {
    const auto &s = arena.nodes[f];
    if (s.op != "select" || s.args.size() != 3) continue;
    const auto &c = arena.nodes[s.args[0]];
    if (c.op != "compare" || c.args.size() != 2 || !c.data.empty()) continue;
    for (unsigned side = 0; side != 2; ++side) {
      const Id v = c.args[side];
      const auto &axis = arena.nodes[v];
      const auto k = arena.value(c.args[1 - side]);
      if (axis.op != "var" || !axis.tag.starts_with("output:") || !axis.bounds || !k ||
          axis.bounds->first.denominator() != 1 || axis.bounds->second.denominator() != 1) continue;
      const Z lo = axis.bounds->first.numerator(), hi = axis.bounds->second.numerator();
      const std::string op = side ? Arena::reverse_comparison(c.tag) : c.tag;
      Z first = lo, last = hi;
      if (op == "le") last = floorq(*k);
      else if (op == "lt") last = -floorq(-*k) - 1;
      else if (op == "ge") first = -floorq(-*k);
      else if (op == "gt") first = floorq(*k) + 1;
      else continue;
      first = std::max(first, lo); last = std::min(last, hi);
      if (first > last || (first == lo && last == hi)) continue;
      return CoordinateGuard{v, first, last};
    }
    // Otherwise a comparison of integer arithmetic over one output coordinate alone (no stored
    // read: e.g. [v mod 2 == 0]) with at most max_coordinate_points values: its points.
    const auto &free = arena.nodes[s.args[0]].free;
    if (free.size() != 1 || !coordinate_arithmetic(s.args[0])) continue;
    const auto &axis = arena.nodes[free[0]];
    if (axis.op != "var" || !axis.tag.starts_with("output:") || !axis.bounds ||
        axis.bounds->first.denominator() != 1 || axis.bounds->second.denominator() != 1 ||
        axis.bounds->second - axis.bounds->first + 1 > Q(max_coordinate_points)) continue;
    return CoordinateGuard{free[0], axis.bounds->first.numerator(), axis.bounds->second.numerator(), true};
  }
  return {};
}

// Whether x is built only from variables, constants, add, mul, idiv, imod and comparisons (no read,
// Call, Fold or other opaque leaf). At most 64 nodes. O(nodes).
inline auto Checker::coordinate_arithmetic(Id x) const -> bool {
  std::vector<Id> todo{x}; std::unordered_set<Id> seen;
  while (!todo.empty()) {
    const Id id = todo.back(); todo.pop_back();
    if (!seen.insert(id).second) continue;
    if (seen.size() > 64) return false;
    const auto &n = arena.nodes[id];
    if (n.op != "var" && n.op != "const" && n.op != "add" && n.op != "mul" && n.op != "idiv" &&
        n.op != "imod" && n.op != "compare") return false;
    todo.insert(todo.end(), n.args.begin(), n.args.end());
  }
  return true;
}

inline auto Checker::masked_body_coefficient(Id expected, Id actual, bool allow_proved_mask) -> std::optional<Id> {
  auto left = masked_exponential_term(expected), right = masked_exponential_term(actual);
  if (!left || !right || left->base2 != right->base2 ||
      (!scalar.alpha.equal(left->predicate, right->predicate) &&
       local_index_form(left->predicate) != local_index_form(right->predicate))) return {};
  if (left->predicate == arena.one && !allow_proved_mask) return {};
  // If a reference exponent has a reduction Call absent from the actual exponent,
  // normalize the complete actual Sum again with exact contribution coverage.
  // Under a term's mask, rebuild its exponent and residual using resolve_under:
  // outside the mask the term is zero; inside, the rebuilt expressions agree.
  // A declined rebuild keeps the original expression.
  if (exponential_mode && right->predicate != arena.one && arena.nodes[right->exponent].facts.finite)
    if (const auto lit = mask_literal(right->predicate, true)) {
      size_t work = 0; bool failed = false;
      const Id rebuilt = resolve_under(right->exponent, *lit, false, work, failed, /*deep=*/true);
      if (!failed && rebuilt != right->exponent && arena.nodes[rebuilt].facts.finite) {
        right->exponent = rebuilt;
        ++arena.stats["masked_exponent_mask_resolutions"];
      }
      // Rule (residual under its mask): likewise for the term's residual factor (a stored value zeroed
      // for an invalid token where the predicate fails). Exact for the masked term. A declined rebuild
      // keeps the residual.
      size_t residual_work = 0; bool residual_failed = false;
      const Id residual = resolve_under(right->residual, *lit, false, residual_work, residual_failed, /*deep=*/true);
      if (!residual_failed && residual != right->residual && arena.nodes[residual].facts.finite) {
        right->residual = residual;
        ++arena.stats["masked_residual_mask_resolutions"];
      }
    }
  if (exponential_mode && arena.nodes[left->exponent].facts.finite && arena.nodes[right->exponent].facts.finite) {
    const auto right_terms = arena.terms(right->exponent);
    for (const auto &[term, scale] : arena.terms(left->exponent)) {
      if (scale == 0 || arena.nodes[term].op != "call" || !exponent_closure ||
          std::any_of(right_terms.begin(), right_terms.end(), [&](const auto &t) { return t.first == term; }))
        continue;
      const auto &call_node = arena.nodes[term];
      if (call_node.data.size() != 1 || call_node.data[0].denominator() != 1 || call_node.data[0] < 0 ||
          call_node.data[0] >= Q(specs.size())) continue;
      const Id sid = call_node.data[0].numerator().convert_to<Id>();
      const std::vector<Id> parameters = call_node.args;
      if (const auto closed = exponent_closure(right->exponent, sid, parameters);
          closed && arena.nodes[*closed].facts.finite) {
        right->exponent = *closed;
        ++arena.stats["masked_exponent_closures"];
      }
      break;
    }
  }
  // Match the actual reference exponent before constructing a scale. The
  // tautology exp(T)=exp(S)*exp(T-S) is not a useful reduction match: choosing
  // S from a different key would manufacture one unique compensation factor
  // per anchor, even when both indices are constants. Reuse the ordinary
  // exponent match's local Add/coefficient contract instead. Numerical
  // ancestors remain opaque identities; there is no candidate key search.
  constexpr size_t maximum_exponent_terms = 32;
  auto bounded_shell = [&](Id exponent) {
    const auto &shell = arena.nodes[exponent];
    return (shell.op != "add" && shell.op != "mul") ||
           shell.args.size() <= maximum_exponent_terms;
  };
  if (!bounded_shell(left->exponent) || !bounded_shell(right->exponent)) return {};
  auto expected_terms = arena.terms(left->exponent), actual_terms = arena.terms(right->exponent);
  if (expected_terms.size() > maximum_exponent_terms || actual_terms.size() > maximum_exponent_terms)
    return {};
  std::map<Id, Q> remaining, expected_by_identity;
  for (const auto &[term, scale] : actual_terms)
    remaining[scalar.alpha.representative(term)] += scale;
  for (const auto &[term, scale] : expected_terms)
    expected_by_identity[scalar.alpha.representative(term)] += scale;
  bool matched_anchor = false;
  for (const auto &[term, scale] : expected_by_identity) {
    if (scale == 0) continue;
    if (term == arena.one) { remaining[term] -= scale; continue; }
    auto found = remaining.find(term);
    if (found == remaining.end() || found->second != scale) {
      ++arena.stats["masked_exponential_unmatched_score_terms"];
      return {};
    }
    matched_anchor = true;
    remaining.erase(found);
  }
  if (!matched_anchor) return {};
  if (left->residual != right->residual &&
      (!exponential_mode || !(scalar.equal(left->residual, right->residual) ||
                              byte_cases_equal(left->residual, right->residual)))) {
    // Rule (read alignment of the residuals, align_reads): the reference residual's reads that the
    // actual residual holds under another spelling of their coordinates are its reads (a copy for this
    // comparison only); then the same two comparisons.
    if (!exponential_mode) return {};
    const Id aligned = align_reads(left->residual, right->residual);
    if (aligned == left->residual || !(scalar.equal(aligned, right->residual) || byte_cases_equal(aligned, right->residual)))
      return {};
    ++arena.stats["masked_residual_read_alignments"];
  }
  std::vector<Id> offsets;
  for (const auto &[term, scale] : remaining)
    if (scale != 0) offsets.push_back(arena.mul({arena.constant(scale), term}));
  Id difference = arena.add(std::move(offsets));
  if (!arena.nodes[difference].facts.finite) return {};
  Id coefficient = canonical_coefficient(arena.exponential(difference, left->base2));
  if (!arena.nodes[coefficient].facts.finite || !arena.nodes[coefficient].facts.pos) return {};
  ++arena.stats["masked_exponential_coefficient_proofs"];
  return coefficient;
}

} // namespace rg
