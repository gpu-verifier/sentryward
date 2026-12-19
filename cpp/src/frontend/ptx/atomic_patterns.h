#pragma once
// Static atomic patterns of one function (order_independent_atomics).
//
// Floating extremum emulation. CUDA has no atomic float max/min on shared memory before sm_90's
// atom.*.f32 max/min, so libraries (for example CuTe's atomic_fmax) emit
//
//     setp.gt.s32  p, x, -1;          // x >= 0 as a signed integer: the sign bit of x is 0
//     @p bra       L;
//     atom.min.u32 _, [a], x;         // sign bit 1
//     bra.uni      J;
//   L:
//     atom.max.s32 _, [a], x;         // sign bit 0
//   J:
//
// Rule. Let key(b) be the order-preserving integer key of an IEEE bit pattern b of width w
// (sign 0: b + 2^(w-1); sign 1: 2^(w-1) - 1 - (b & (2^(w-1) - 1))), and keymax / keymin the
// maximum / minimum by key. For a payload x with sign bit 0, a signed integer max of the element
// with x is keymax(element, x) for every element value: a sign-1 element is negative as a signed
// integer and loses; a sign-0 element compares by its magnitude bits. For a payload with sign bit
// 1, an unsigned integer min with x is keymax(element, x): a sign-0 element is below 2^(w-1) and
// stays; a sign-1 element compares by its magnitude, the smaller one being the larger float. The
// float minimum is the dual (signed min on sign 0, unsigned max on sign 1). So when the two sites
// are reached only under those sign conditions, with the same address and payload registers, every
// execution of either site performs the one update keymax(element, x) (keymin), which is
// commutative, associative and idempotent: the element's final contents are keymax of its prior
// contents and all payloads, whatever the order, and whichever branch was taken for a payload.
// keymax is the floating maximum for every pair of non-NaN values except +0 against -0 (keymax gives
// +0), which are the same real number: in the comparison's ideal-real reading the element is the
// Maximum (Minimum) of its prior contents and the payloads. A NaN payload is outside that reading.
//
// Recognized only as above (structurally, no data-flow assumption):
// - the fallthrough site directly follows the branch, and no label or branch names it;
// - the taken site is the branch's target, the instruction before it does not fall through
//   (an unpredicated bra, ret or exit), and no other branch (direct or indirect) names it;
// - the branch's predicate is the single destination of the setp directly before it, a signed
//   compare of the payload register with 0 or -1 (gt -1, ge 0: sign 0; lt 0, le -1: sign 1);
// - both sites are unpredicated atom/red of the same space and qualifiers apart from the
//   operation and type, the same address operand and payload register, of width 32 or 64, the
//   sign-0 site signed and the sign-1 site unsigned, with operations (max, min) for the float
//   maximum or (min, max) for the float minimum.
// O(instructions + labels), once per function.
#include "module.h"

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <unordered_map>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sentryward::frontend::ptx {

enum class FloatExtremumSite : std::uint8_t { kNone = 0, kMax32, kMin32, kMax64, kMin64 };

namespace atomic_patterns_detail {
inline std::string_view Text(const Module &module, const Instruction &i, std::size_t k) {
  if (k >= i.operands.size()) return {};
  auto text = module.view(i.operands[k]);
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);
  return text;
}
// The operation, type and the other qualifiers of an atom/red max/min site.
struct Extremum {
  std::string operation, type;
  std::vector<std::string> rest;
};
inline std::optional<Extremum> ExtremumOf(const Instruction &i) {
  if ((i.opcode != "atom" && i.opcode != "red") || i.predicate) return std::nullopt;
  Extremum e;
  for (const auto &m : i.modifiers) {
    if (m == "max" || m == "min") {
      if (!e.operation.empty()) return std::nullopt;
      e.operation = m;
    } else if (m == "s32" || m == "u32" || m == "s64" || m == "u64") {
      if (!e.type.empty()) return std::nullopt;
      e.type = m;
    } else e.rest.push_back(m);
  }
  if (e.operation.empty() || e.type.empty()) return std::nullopt;
  return e;
}
} // namespace atomic_patterns_detail

inline std::vector<FloatExtremumSite> FloatExtremumSites(const Module &module, const Function &function) {
  namespace d = atomic_patterns_detail;
  const auto &code = function.instructions;
  std::vector<FloatExtremumSite> result(code.size(), FloatExtremumSite::kNone);
  // Per instruction index: how many labels and how many branches (direct or indirect) name it.
  std::vector<std::uint32_t> labelled(code.size() + 1), targeted(code.size() + 1);
  for (const auto &label : function.labels)
    if (label.instruction < labelled.size()) ++labelled[label.instruction];
  for (const auto &i : code) {
    if (i.branch_target && *i.branch_target < targeted.size()) ++targeted[*i.branch_target];
    for (const auto t : i.indirect_targets)
      if (t < targeted.size()) ++targeted[t];
  }
  const auto falls_through = [&](const Instruction &i) {
    if (i.predicate) return true;
    return !(i.opcode == "bra" || i.opcode == "ret" || i.opcode == "exit");
  };
  for (std::size_t k = 2; k < code.size(); ++k) {
    const auto &branch = code[k - 1], &setp = code[k - 2], &fall = code[k];
    if (branch.opcode != "bra" || !branch.predicate || !branch.branch_target || !branch.indirect_targets.empty())
      continue;
    const auto j = *branch.branch_target;
    if (j >= code.size() || j == k || j == 0) continue;
    const auto &taken = code[j];
    const auto fe = d::ExtremumOf(fall), te = d::ExtremumOf(taken);
    if (!fe || !te || fe->rest != te->rest || fall.opcode != taken.opcode) continue;
    // Reachability: the fallthrough site only from the branch, the taken site only by it.
    if (labelled[k] || targeted[k] || targeted[j] != 1 || falls_through(code[j - 1])) continue;
    // The setp: p = (x cmp c), signed, one destination, directly before the branch.
    if (setp.opcode != "setp" || setp.predicate || setp.destinations.size() != 1 ||
        setp.destinations[0] != *branch.predicate || setp.operands.size() != 3)
      continue;
    std::string compare, width;
    for (const auto &m : setp.modifiers) {
      if (m == "gt" || m == "ge" || m == "lt" || m == "le") compare = m;
      else if (m == "s32" || m == "s64") width = m.substr(1);
      else { compare.clear(); break; }
    }
    if (compare.empty() || width.empty()) continue;
    const auto x = d::Text(module, setp, 1), c = d::Text(module, setp, 2);
    bool sign0_when_true;
    if ((compare == "gt" && c == "-1") || (compare == "ge" && c == "0")) sign0_when_true = true;
    else if ((compare == "lt" && c == "0") || (compare == "le" && c == "-1")) sign0_when_true = false;
    else continue;
    // The taken site runs when the predicate (negated or not) holds.
    const bool taken_sign0 = branch.predicate_negated ? !sign0_when_true : sign0_when_true;
    const auto &sign0 = taken_sign0 ? *te : *fe, &sign1 = taken_sign0 ? *fe : *te;
    const auto &site0 = taken_sign0 ? taken : fall, &site1 = taken_sign0 ? fall : taken;
    if (sign0.type != "s" + width || sign1.type != "u" + width) continue;
    // Operands: atom d, [a], b / red [a], b: the same address and payload register x.
    const std::size_t at = fall.opcode == "atom" ? 1 : 0;
    if (site0.operands.size() != at + 2 || site1.operands.size() != at + 2) continue;
    if (d::Text(module, site0, at) != d::Text(module, site1, at) || d::Text(module, site0, at + 1) != x ||
        d::Text(module, site1, at + 1) != x || x.empty() || x.front() != '%')
      continue;
    FloatExtremumSite kind;
    if (sign0.operation == "max" && sign1.operation == "min")
      kind = width == "32" ? FloatExtremumSite::kMax32 : FloatExtremumSite::kMax64;
    else if (sign0.operation == "min" && sign1.operation == "max")
      kind = width == "32" ? FloatExtremumSite::kMin32 : FloatExtremumSite::kMin64;
    else continue;
    result[k] = kind;
    result[j] = kind;
  }
  return result;
}

// Order-free global reductions (class mode, unit_classes.cpp PreconditionScan). The global atomic
// sites of a function are admitted as one order-free pattern per element when every global atomic
// site is
// - an atom/red (space .global, or generic) of add, min, max, and, or or xor on a scalar type, whose
//   returned old value is unread (destination `_` or a register no other instruction names), or
// - a cp.reduce.async.bulk (not .tensor) into .global of add, min, max, and, or or xor,
// and all of them have one element width (from the type qualifier); or every global atomic site is
// a TMA tensor reduction (cp.reduce.async.bulk.tensor) of one such operation through one tensor-map
// register that at most one instruction defines (one tensor map: one element type and width). Then
// the sites write global memory only by element-wise atomic read-modify-writes of one width, which
// are naturally aligned (PTX ISA: atom/red addresses must be naturally aligned; cp.reduce.async.bulk
// addresses are 16-byte aligned and elements are whole): two of them either update the same element
// or disjoint bytes, and they never pass a value from one unit to another (no returned value is
// read). The element's final contents are one reduction of all units' contributions (the value stage
// combines them, or refuses lifting). A site of any other form (a used returned value, cas, exch,
// inc, dec, a vector or packed type, TMA tensor reductions mixed with other atomics) leaves every
// site to the precondition. Returns, per instruction id, whether the site is admitted (all false
// when any global atomic site is not). O(instructions x registers), once.
inline std::vector<bool> OrderFreeGlobalReductions(const Function &function) {
  std::vector<bool> result(function.instructions.size());
  const auto in = [](const std::string &m, std::initializer_list<std::string_view> set) {
    for (const auto x : set) if (m == x) return true;
    return false;
  };
  std::optional<unsigned> width;
  std::optional<std::string> tensor_map, tensor_op;
  std::vector<std::uint32_t> sites, returning;
  for (const auto &i : function.instructions) {
    const bool rmw = i.opcode == "atom" || i.opcode == "red";
    const bool bulk = i.opcode == "cp" && i.modifiers.size() >= 3 && i.modifiers[0] == "reduce" &&
                      i.modifiers[1] == "async" && i.modifiers[2] == "bulk";
    if (!rmw && !bulk) continue;
    if (rmw && !i.modifiers.empty() && i.modifiers[0] == "async") continue; // red.async: shared::cluster
    bool global = false, shared = false, tensor = false, generic = true;
    std::optional<std::string> op, type;
    for (const auto &m : i.modifiers) {
      if (m == "global") { global = true; generic = false; }
      else if (m.starts_with("shared")) { shared = true; generic = false; }
      else if (m == "local" || m == "const" || m.starts_with("param")) generic = false;
      else if (m == "tensor") tensor = true;
      else if (in(m, {"add", "min", "max", "and", "or", "xor", "inc", "dec", "cas", "exch"})) {
        if (op) return std::vector<bool>(function.instructions.size());
        op = m;
      } else if (in(m, {"u16", "s16", "b16", "f16", "bf16", "u32", "s32", "b32", "f32", "u64", "s64", "b64", "f64"})) {
        type = type ? std::string("repeated") : m;
      } else if (m.find_first_of("0123456789") != std::string::npos && m.find("::") == std::string::npos &&
                 !(m.size() == 2 && m[1] == 'd')) {
        type = "packed"; // f16x2, bf16x2, v2, v4, ...: not one scalar element
      }
    }
    // A bulk reduction names both spaces (.global.shared::cta); it writes global memory when it names .global.
    if (bulk ? !global : !(global || generic)) continue;
    (void)shared;
    if (bulk && tensor) {
      // A TMA tensor reduction: its element type is its tensor map's. Admitted only when every
      // global atomic site is a TMA tensor reduction of one operation through one tensor-map
      // register defined at most once (one map, so one element type and width); checked below.
      if (!op || !in(*op, {"add", "min", "max", "and", "or", "xor"}) || i.registers.empty())
        return std::vector<bool>(function.instructions.size());
      if (tensor_map && (*tensor_map != i.registers.front() || *tensor_op != *op))
        return std::vector<bool>(function.instructions.size());
      tensor_map = i.registers.front();
      tensor_op = *op;
      sites.push_back(i.id);
      continue;
    }
    if (!op || !in(*op, {"add", "min", "max", "and", "or", "xor"}) || !type || *type == "packed" || *type == "repeated")
      return std::vector<bool>(function.instructions.size());
    const auto digits = type->find_first_of("0123456789");
    const unsigned w = digits == std::string::npos ? 0 : static_cast<unsigned>(std::stoul(type->substr(digits)));
    if (w != 16 && w != 32 && w != 64) return std::vector<bool>(function.instructions.size());
    if (width && *width != w) return std::vector<bool>(function.instructions.size());
    width = w;
    sites.push_back(i.id);
    if (i.opcode == "atom") returning.push_back(i.id);
  }
  if (sites.empty()) return result;
  if (tensor_map) {
    // TMA tensor reductions only, and the tensor-map register has at most one definition.
    if (width) return result;
    std::size_t definitions = 0;
    for (const auto &i : function.instructions)
      definitions += std::count(i.destinations.begin(), i.destinations.end(), *tensor_map);
    if (definitions > 1) return result;
    for (const auto id : sites) result[id] = true;
    return result;
  }
  // Per register name, the number of instructions that name it (ExactlyCommutativeAtomics).
  std::unordered_map<std::string_view, std::uint32_t> naming;
  for (const auto &i : function.instructions) {
    std::vector<std::string_view> names(i.registers.begin(), i.registers.end());
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const auto name : names) ++naming[name];
  }
  for (const auto id : returning) {
    const auto &atomic = function.instructions[id];
    for (const auto &destination : atomic.destinations) {
      if (destination == "_") continue;
      const bool own = std::find(atomic.registers.begin(), atomic.registers.end(), destination) !=
                       atomic.registers.end();
      const auto found = naming.find(destination);
      if (found != naming.end() && found->second > (own ? 1U : 0U))
        return std::vector<bool>(function.instructions.size());
    }
  }
  for (const auto id : sites) result[id] = true;
  return result;
}

} // namespace sentryward::frontend::ptx
