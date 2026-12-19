#pragma once
#include "input.hpp"
namespace rg {
// Structural analysis before import (as FloatingIdiomPlan): fixed-size integer idioms whose value is
// a plain integer function of one input node. No kernel-name or magic-constant-only rules; every
// node of the pattern, its operation, type, operand edge and constant is checked.
//
// Signed floor division by 2^k (k in [1, 31]) on s32, as CuTe DSL lowers Python `x // 2^k` (and the
// usual truncating-shift-with-correction spelling):
//   z = x >>s 31;  t = (u32)z >>u (32 - k);  b = x + (s32)t;  q = b >>s k;
//   m = (b32)b & (2^32 - 2^k);  p = [x < 0] & [(b32)x != m];  r = q + (s32)select(p, -1, 0).
// ((b32)x may also be a second read of the same input element as b32.)
// For every s32 x: z = -[x < 0]; t = (2^k - 1) [x < 0]; b = x + t without overflow (t > 0 only for
// x < 0, then b <= 2^k - 2); q = floor(b / 2^k); m is the bit pattern of 2^k q (the low k bits of b
// cleared), so (b32)x != m is x != 2^k q. For x >= 0, t = 0 and r = q = floor(x / 2^k). For x < 0,
// q = floor((x + 2^k - 1) / 2^k) = ceil(x / 2^k), and r = ceil(x / 2^k) - [2^k does not divide x] =
// floor(x / 2^k). So r = floor(x / 2^k) = idiv(x, 2^k) exactly, for every x. The two commutative
// operand orders of each Add, BitAnd and the not-equal Compare are accepted; only Bitcasts between
// 32-bit integer types appear on the edges. O(1) per node.
//
// Exclusive OR as a difference: (a | b) - (a & b) on w-bit integer words, the
// spelling of a tensor-tensor xor in a capture without one. The set bits of a & b are a subset of the
// set bits of a | b, and a | b = (a ^ b) + (a & b) with disjoint bits, so (a | b) - (a & b) = a ^ b
// exactly, without a borrow; for a signed type all three operations are taken modulo 2^w and the
// result reinterprets the same w bits as a ^ b does. So the Subtract is the BitXor of the same two
// operand edges, for every a and b. Matched: Subtract (no attributes, plain edges) of a BitOr and a
// BitAnd of its type (no attributes) whose two operand edges are the same two edges (node, conversion
// and converted type), in either order. O(1) per node.
struct IntegerIdiomPlan {
  std::vector<Id> floor_source;
  std::vector<unsigned char> floor_shift;
  // The BitOr node of a Subtract matched as (a | b) - (a & b), else invalid.
  std::vector<Id> xor_source;
  size_t floor_divisions = 0, xor_differences = 0;
  IntegerIdiomPlan() = default;
  IntegerIdiomPlan(const std::vector<RawNode> &nodes, Arena &arena)
      : floor_source(nodes.size(), invalid), floor_shift(nodes.size(), 0), xor_source(nodes.size(), invalid) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      if ((i & 4095) == 0) arena.check();
      if (const auto match = match_floor_division(nodes, Id(i))) {
        floor_source[i] = match->first;
        floor_shift[i] = static_cast<unsigned char>(match->second);
        ++floor_divisions;
      } else if (const Id source = match_xor_difference(nodes, Id(i)); source != invalid) {
        xor_source[i] = source;
        ++xor_differences;
      }
    }
  }
  // The BitOr node when `root` is the Subtract (a | b) - (a & b) above, else invalid.
  static Id match_xor_difference(const std::vector<RawNode> &nodes, Id root) {
    const auto &n = nodes[root];
    if (n.kind != "Operation" || n.name != "Subtract" || n.operands.size() != 2 || !n.attributes.empty()) return invalid;
    const std::string &t = n.type;
    if (t.size() < 2 || (t[0] != 's' && t[0] != 'u' && t[0] != 'b') ||
        t.find_first_not_of("0123456789", 1) != std::string::npos || t.size() > 3)
      return invalid;
    const unsigned w = unsigned(std::stoul(t.substr(1)));
    if (w == 0 || w > 64) return invalid;
    for (const auto &e : n.operands)
      if (!e.conversion.empty() || !e.converted_type.empty() || e.node >= nodes.size()) return invalid;
    const auto &either = nodes[n.operands[0].node], &both = nodes[n.operands[1].node];
    const auto binary = [&](const RawNode &m, const char *name) {
      return m.kind == "Operation" && m.name == name && m.type == t && m.operands.size() == 2 && m.attributes.empty();
    };
    if (!binary(either, "BitOr") || !binary(both, "BitAnd")) return invalid;
    const auto same = [](const Edge &x, const Edge &y) {
      return x.node == y.node && x.conversion == y.conversion && x.converted_type == y.converted_type;
    };
    const auto &p = either.operands, &q = both.operands;
    if ((same(p[0], q[0]) && same(p[1], q[1])) || (same(p[0], q[1]) && same(p[1], q[0])))
      return n.operands[0].node;
    return invalid;
  }
  Id xor_input(Id id) const { return id < xor_source.size() ? xor_source[id] : invalid; }
  // The s32 node x and k when node `id` is the signed floor division of x by 2^k above.
  static std::optional<std::pair<Id, unsigned>> match_floor_division(const std::vector<RawNode> &nodes, Id root) {
    static const std::set<std::string> word32{"s32", "u32", "b32"};
    auto operation = [&](Id id, const char *name, const char *type, size_t arity, const char *attributes = "") {
      if (id >= nodes.size()) return false;
      const auto &n = nodes[id];
      return n.kind == "Operation" && n.name == name && n.type == type && n.operands.size() == arity &&
             (n.attributes == attributes || n.attributes == std::string(attributes) + " ");
    };
    // The node an edge reads, through at most a Bitcast between 32-bit integer types into `type`.
    auto source = [&](const Edge &e, const std::string &type) -> Id {
      if (e.node >= nodes.size() || !word32.contains(nodes[e.node].type)) return invalid;
      if (e.conversion.empty()) return nodes[e.node].type == type ? e.node : invalid;
      if (e.conversion != "Bitcast(" + nodes[e.node].type + " -> " + type + ")") return invalid;
      if (!e.converted_type.empty() && e.converted_type != type) return invalid;
      return e.node;
    };
    // An integer constant read by an edge, as its value modulo 2^32.
    auto constant = [&](const Edge &e) -> std::optional<uint64_t> {
      if (e.node >= nodes.size()) return {};
      const auto &n = nodes[e.node];
      if (n.kind != "Constant" || !n.operands.empty() || !n.attributes.empty() || !word32.contains(n.type)) return {};
      if (!e.conversion.empty() && source(e, e.converted_type.empty() ? n.type : e.converted_type) == invalid) return {};
      const size_t first = !n.name.empty() && n.name[0] == '-' ? 1 : 0;
      if (n.name.size() == first || n.name.size() > 21 ||
          n.name.find_first_not_of("0123456789", first) != std::string::npos) return {};
      return modz(Z(n.name), pow2(32)).convert_to<uint64_t>();
    };
    // The same 32 bits: one node, or two reads of one input element (same allocation and address
    // edges) as different 32-bit integer types (a load reused as s32 and as b32).
    auto same_bits = [&](Id u, Id v) {
      if (u == v) return true;
      if (u == invalid || v == invalid || u >= nodes.size() || v >= nodes.size()) return false;
      const auto &a = nodes[u], &b = nodes[v];
      if (a.kind != b.kind || (a.kind != "InputValue" && a.kind != "InitialCell") || a.name != b.name ||
          !word32.contains(a.type) || !word32.contains(b.type) || a.operands.size() != b.operands.size() ||
          a.attributes != b.attributes)
        return false;
      for (size_t j = 0; j < a.operands.size(); ++j)
        if (a.operands[j].node != b.operands[j].node || a.operands[j].conversion != b.operands[j].conversion ||
            a.operands[j].converted_type != b.operands[j].converted_type)
          return false;
      return true;
    };
    if (!operation(root, "Add", "s32", 2)) return {};
    const auto &sum = nodes[root].operands;
    for (size_t order = 0; order < 2; ++order) {
      const Id q = source(sum[order], "s32"), selected = source(sum[1 - order], "s32");
      if (q == invalid || selected == invalid || !operation(q, "ShiftRight", "s32", 2) ||
          (!operation(selected, "Select", "b32", 3) && !operation(selected, "Select", "s32", 3) &&
           !operation(selected, "Select", "u32", 3)))
        continue;
      const auto k = constant(nodes[q].operands[1]);
      if (!k || *k < 1 || *k > 31) continue;
      const Id b = source(nodes[q].operands[0], "s32");
      if (b == invalid || !operation(b, "Add", "s32", 2)) continue;
      const auto &arms = nodes[selected].operands;
      if (constant(arms[1]) != uint64_t(0xFFFFFFFFu) || constant(arms[2]) != uint64_t(0)) continue;
      const Id p = arms[0].conversion.empty() ? arms[0].node : invalid;
      if (p == invalid || !operation(p, "BitAnd", "pred", 2)) continue;
      // b = x + (s32)((u32)(x >>s 31) >>u (32 - k)).
      for (size_t side = 0; side < 2; ++side) {
        const Id x = source(nodes[b].operands[side], "s32"), t = source(nodes[b].operands[1 - side], "s32");
        if (x == invalid || t == invalid || nodes[x].type != "s32" || !operation(t, "ShiftRight", "u32", 2) ||
            constant(nodes[t].operands[1]) != uint64_t(32 - *k))
          continue;
        const Id z = source(nodes[t].operands[0], "u32");
        if (z == invalid || !operation(z, "ShiftRight", "s32", 2) || source(nodes[z].operands[0], "s32") != x ||
            constant(nodes[z].operands[1]) != uint64_t(31))
          continue;
        // p = [x < 0] & [(b32)x != (b32)b & (2^32 - 2^k)].
        const uint64_t mask = (uint64_t(1) << 32) - (uint64_t(1) << *k);
        const auto negative = [&](Id c) {
          return operation(c, "Compare", "pred", 2, "predicate=lt") &&
                 source(nodes[c].operands[0], "s32") == x && constant(nodes[c].operands[1]) == uint64_t(0);
        };
        const auto inexact = [&](Id c) {
          if (!operation(c, "Compare", "pred", 2, "predicate=ne")) return false;
          const auto &e = nodes[c].operands;
          for (size_t j = 0; j < 2; ++j) {
            const Id masked = source(e[1 - j], "b32");
            if (!same_bits(source(e[j], "b32"), x) || masked == invalid || !operation(masked, "BitAnd", "b32", 2)) continue;
            const auto &f = nodes[masked].operands;
            for (size_t m = 0; m < 2; ++m)
              if (source(f[m], "b32") == b && constant(f[1 - m]) == mask) return true;
          }
          return false;
        };
        const auto &both = nodes[p].operands;
        if (!both[0].conversion.empty() || !both[1].conversion.empty()) continue;
        if ((negative(both[0].node) && inexact(both[1].node)) || (negative(both[1].node) && inexact(both[0].node)))
          return std::pair(x, unsigned(*k));
      }
    }
    return {};
  }
  Id floor_input(Id id) const { return id < floor_source.size() ? floor_source[id] : invalid; }
  unsigned floor_bits(Id id) const { return id < floor_shift.size() ? floor_shift[id] : 0; }
};
} // namespace rg
