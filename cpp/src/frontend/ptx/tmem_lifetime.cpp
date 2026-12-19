#include "tmem_lifetime.h"
#include "sentryward/support/text.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_set>

namespace sentryward::frontend::ptx {
namespace {
using PointerMap = std::unordered_map<std::string_view, TmemPointer>;
struct Atom {
  TmemAtomSite site;
  TmemLaneExecutions lanes;
  std::deque<RecordHolder> held; // the Full reads `lanes` views (ExpansionSite::Tmem); stable addresses
};
using Atoms = std::map<TmemAllocationId, Atom>;
// One lane's records for the analysis passes. BlockScaleTmem expands the lane;
// Tmem never does: every pass walks metadata, and a step that reads values gets
// the record read at that position (Full, or a Slice of the registers it
// names). On an expanded lane, whichever site expanded it, the Expanded
// element serves both, as lowering's own reads do.
class LaneRecords {
public:
  LaneRecords(const CtaFacts &facts, LaneRef lane, ExpansionSite site) : facts_(facts), lane_(lane) {
    if (site != ExpansionSite::Tmem) (void)facts.ExpandLane(lane, site);
    expanded_ = facts.Expanded(lane);
  }
  [[nodiscard]] std::size_t size() const { return facts_.Size(lane_); }
  [[nodiscard]] RecordView Meta(std::size_t pos) const { return facts_.Meta({lane_, pos}); }
  // The record at `pos` with every value; valid until Values reads another position.
  [[nodiscard]] RecordView Values(std::size_t pos) {
    if (expanded_) return Meta(pos);
    if (!held_ || held_pos_ != pos) {
      held_ = facts_.ReadFull({lane_, pos});
      held_pos_ = pos;
    }
    return held_.view();
  }
  [[nodiscard]] RecordHolder Hold(std::size_t pos) const { return facts_.ReadFull({lane_, pos}); }
  [[nodiscard]] bool expanded() const noexcept { return expanded_; }
  // The record at `pos` with the values an operand's resolution reads: the
  // registers its text and its split base name (ResolveExpression reads no
  // other); valid until the next Operand call.
  [[nodiscard]] RecordView Operand(std::size_t pos, std::string_view operand);

private:
  const CtaFacts &facts_;
  LaneRef lane_;
  bool expanded_ = false;
  RecordHolder held_, operand_;
  std::size_t held_pos_ = 0;
  std::vector<RegId> slice_;
};
std::string_view Strip(std::string_view text) {
  text = TrimSpace(text);
  return text.size() >= 2 && text.front() == '[' && text.back() == ']'
             ? TrimSpace(text.substr(1, text.size() - 2))
             : text;
}
std::string Opcode(const Instruction &instruction) {
  auto result = instruction.opcode;
  for (const auto &modifier : instruction.modifiers)
    result += "." + modifier;
  return result;
}
TmemAtomSite Site(const FactSource &facts, std::uint32_t warp,
                  const RecordView &execution) {
  const auto &instruction =
      facts.function().instructions.at(execution.instruction_id());
  return {warp, instruction.id, execution.occurrence(), instruction.line,
          Opcode(instruction)};
}
void Poll(const TmemAnalysisOptions &options, std::size_t &count) {
  if ((++count & 4095) == 0 && options.poll)
    options.poll();
}
// Per static instruction, whether `select` holds: the passes below test it per record by index
// instead of comparing the instruction's strings. O(instructions).
template <class Select> std::vector<bool> InstructionFlags(const Function &function, Select select) {
  std::vector<bool> flags(function.instructions.size());
  for (std::size_t id = 0; id < flags.size(); ++id) flags[id] = select(function.instructions[id]);
  return flags;
}
bool TmemAsync(const Instruction &instruction) {
  return instruction.opcode == "tcgen05" && instruction.semantics.category == "async";
}
Atoms MakeAtoms(const CtaFacts &facts, ExpansionSite site,
                const TmemAnalysisOptions &options) {
  const auto lifetime = InstructionFlags(facts.function(), [](const Instruction &instruction) {
    return instruction.semantics.category == "tmem_lifetime";
  });
  Atoms atoms;
  std::size_t count = 0;
  for (std::size_t index = 0; index < facts.LaneCount(); ++index) {
    const auto lane = facts.Lane(index);
    const auto warp = facts.Warp(lane), lane_id = facts.LaneId(lane);
    LaneRecords records(facts, lane, site);
    for (std::size_t pos = 0; pos < records.size(); ++pos) {
      Poll(options, count);
      const auto execution = records.Meta(pos);
      if (!lifetime[execution.instruction_id()])
        continue;
      const TmemAllocationId key{warp, execution.instruction_id(),
                                 execution.occurrence()};
      auto [found, inserted] = atoms.try_emplace(key);
      if (inserted)
        found->second.site = Site(facts, warp, execution);
      if (records.expanded())
        found->second.lanes.emplace_back(lane_id, execution);
      else
        found->second.lanes.emplace_back(lane_id, found->second.held.emplace_back(records.Hold(pos)).view());
    }
  }
  return atoms;
}
bool FullWarp(const Atom &atom) {
  std::uint32_t mask = 0;
  for (const auto &[lane, _] : atom.lanes) {
    if (lane >= 32)
      return false;
    mask |= std::uint32_t{1} << lane;
  }
  return mask == std::numeric_limits<std::uint32_t>::max() &&
         atom.lanes.size() == 32;
}
std::optional<unsigned> CtaGroup(const Instruction &instruction) {
  std::optional<unsigned> group;
  for (const auto &modifier : instruction.modifiers) {
    if (modifier == "cta_group::1" || modifier == "cta_group::2") {
      if (group)
        return {};
      group = modifier.back() - '0';
    }
  }
  return group;
}
std::optional<Integer> Known(const FactSource &facts,
                             const RecordView &execution,
                             std::string_view token) {
  token = TrimSpace(token);
  if (auto integer = ParseInteger(token))
    return integer;
  if (const auto *value = facts.Value(execution, token)) {
    // A table atom (class mode) is its plain value: a TMEM address is CTA-local.
    const auto plain = PlainValue(*value);
    if (const auto *integer = std::get_if<Integer>(&plain))
      return *integer;
  }
  const auto &parameters = facts.launch().parameters();
  const auto fixed = parameters.find(std::string(token));
  if (fixed != parameters.end())
    return fixed->second;
  return {};
}
template <class Lookup>
ResolvedTmemOperand ResolveExpression(const FactSource &facts,
                                      const RecordView &execution,
                                      std::string_view token,
                                      Lookup &&pointer) {
  token = TrimSpace(token);
  if (auto integer = ParseInteger(token))
    return *integer;
  if (auto found = pointer(token))
    return *found;
  if (auto integer = Known(facts, execution, token))
    return *integer;
  if (auto split = SplitAddress(token)) {
    if (auto found = pointer(split->first)) {
      if (auto added = found->AddEncoded(split->second))
        return *added;
    } else if (auto integer = Known(facts, execution, split->first))
      return Integer(*integer + split->second);
  }
  return {};
}
std::optional<TmemPointer> FindPointer(const PointerMap &pointers,
                                       std::string_view name) {
  auto found = pointers.find(name);
  return found == pointers.end() ? std::nullopt
                                 : std::optional(found->second);
}
ResolvedTmemOperand ResolveExpression(const FactSource &facts,
                                      const RecordView &execution,
                                      std::string_view token,
                                      const PointerMap &pointers) {
  return ResolveExpression(
      facts, execution, token,
      [&](std::string_view name) { return FindPointer(pointers, name); });
}
// The TmemPointer alternative of ResolveExpression(token, pointers), found in
// the same order without reading a value. The one exception: a pointer split
// base is taken only after Known(token) failed, because an integer answer at
// that step takes precedence over it.
std::optional<TmemPointer> ResolvePointer(const FactSource &facts,
                                          const RecordView &execution,
                                          std::string_view token,
                                          const PointerMap &pointers) {
  token = TrimSpace(token);
  if (ParseInteger(token))
    return {};
  if (auto found = FindPointer(pointers, token))
    return found;
  // Without a '+' or '-' after its first character, the token splits to
  // itself or not at all, and FindPointer(token) has just failed.
  if (token.find_first_of("+-", 1) == std::string_view::npos)
    return {};
  if (auto split = SplitAddress(token)) {
    if (auto found = FindPointer(pointers, split->first)) {
      if (Known(facts, execution, token)) {
        return {};
      }
      return found->AddEncoded(split->second);
    }
  }
  return {};
}
std::optional<Integer> UniformInteger(const FactSource &facts,
                                      const Atom &atom,
                                      std::string_view operand) {
  std::optional<Integer> result;
  const PointerMap empty;
  for (const auto &[_, execution] : atom.lanes) {
    const auto value =
        ResolveExpression(facts, execution, Strip(operand), empty);
    const auto *integer = std::get_if<Integer>(&value);
    if (!integer || (result && *result != *integer))
      return {};
    result = *integer;
  }
  return result;
}
// Every lane's integer value of `operand`, or none when a lane's value is not a known
// integer. O(lanes of the atom).
std::optional<std::set<Integer>> LaneIntegers(const FactSource &facts, const Atom &atom,
                                              std::string_view operand) {
  std::set<Integer> result;
  const PointerMap empty;
  for (const auto &[_, execution] : atom.lanes) {
    const auto value = ResolveExpression(facts, execution, Strip(operand), empty);
    const auto *integer = std::get_if<Integer>(&value);
    if (!integer) return std::nullopt;
    result.insert(*integer);
  }
  return result;
}
// Whether every thread of `warp` exists in the CTA (a partial last warp has fewer). O(32).
bool WarpIsFull(const FactSource &facts, std::uint32_t warp) {
  for (std::uint32_t lane = 0; lane < 32; ++lane)
    if (!facts.FindLane(warp, lane)) return false;
  return true;
}
// The lanes of a full warp that an aligned lifetime atom lacks, as text.
std::string MissingLanes(const Atom &atom) {
  std::set<std::uint32_t> present;
  for (const auto &[lane, _] : atom.lanes) present.insert(lane);
  std::string text;
  for (std::uint32_t lane = 0; lane < 32; ++lane)
    if (!present.contains(lane)) text += (text.empty() ? "" : ",") + std::to_string(lane);
  return text;
}
std::string Hex(const Integer &integer) {
  std::ostringstream result;
  if (integer < 0)
    result << '-' << std::hex << -integer;
  else
    result << std::hex << integer;
  return result.str();
}
void AllocationRecords(const FactSource &facts, const Atoms &atoms,
                       const TmemAnalysisOptions &options,
                       TmemProvenanceIndex &result) {
  for (const auto &[key, atom] : atoms) {
    const auto &instruction =
        facts.function().instructions[key.instruction_index];
    if (instruction.semantics.operation != "alloc")
      continue;
    const auto issue = [&](std::string code, std::string message) {
      result.issues.push_back({std::move(code), std::move(message), atom.site});
    };
    // PTX ISA tcgen05.alloc: .aligned ("all threads in the warp must execute the same
    // instruction") and "the behavior of the instruction is undefined if ... any thread in
    // the warp has exited": in a full warp a missing lane is undefined behavior.
    if (!FullWarp(atom)) {
      if (WarpIsFull(facts, atom.site.warp))
        issue("tmem_lifetime_lanes_missing",
              "tcgen05.alloc is not executed by every thread of its full warp (missing lanes " +
                  MissingLanes(atom) + "; undefined behavior)");
      else
        issue("tmem_noncollective_lifetime",
              "tcgen05.alloc must be executed by all 32 threads of its warp");
      continue;
    }
    const auto group = CtaGroup(instruction);
    if (group != 1 && !(options.allow_cta_group2 && group == 2)) {
      issue("tmem_cta_group_2",
            "cta_group::2 allocation spans two CTAs and is not projected into "
            "the one-CTA lifetime model");
      continue;
    }
    if (instruction.operands.size() != 2) {
      issue("tmem_malformed_alloc",
            "tcgen05.alloc must provide a shared destination and nCols");
      continue;
    }
    // PTX ISA tcgen05.alloc: "If no state space is specified then Generic Addressing is used.
    // If the address specified by dst does not fall within the address window of .shared::cta
    // state space then the behavior is undefined." A generic dst that every lane holds as a
    // pointer into a global or parameter object is decided outside that window; a .shared::cta
    // dst, or any other value, is not decided here.
    if (std::find(instruction.modifiers.begin(), instruction.modifiers.end(), "shared::cta") ==
        instruction.modifiers.end()) {
      auto token = Strip(facts.module().view(instruction.operands[0]));
      if (const auto split = SplitAddress(token)) token = split->first;
      std::string object;
      bool outside = !atom.lanes.empty();
      for (const auto &[_, execution] : atom.lanes) {
        const auto *found = facts.Value(execution, TrimSpace(token));
        const auto plain = found ? std::optional<Scalar>(PlainValue(*found)) : std::nullopt;
        const auto *value = plain ? &*plain : nullptr;
        if (const auto *global = value ? std::get_if<AllocationPointer>(value) : nullptr) object = global->resource;
        else if (value && std::holds_alternative<ParameterPointer>(*value)) object = "kernel parameter space";
        else { outside = false; break; }
      }
      if (outside) {
        issue("tmem_alloc_destination_outside_shared_window",
              "generic tcgen05.alloc destination points into " + object +
                  ", outside the .shared::cta window (undefined behavior)");
        continue;
      }
    }
    const auto slot = UniformInteger(
        facts, atom, facts.module().view(instruction.operands[0]));
    const auto column_values = LaneIntegers(
        facts, atom, facts.module().view(instruction.operands[1]));
    if (!slot) {
      issue("tmem_unresolved_alloc_slot",
            "allocation result shared-memory slot is not lane-uniform and "
            "statically known");
      continue;
    }
    if (!column_values) {
      issue("tmem_unresolved_alloc_size",
            "allocation nCols is not statically known in every lane");
      continue;
    }
    // PTX ISA tcgen05.alloc: "The behavior of the instruction is undefined if all the threads
    // in the warp do not use the same values of nCols".
    if (column_values->size() != 1) {
      std::string values;
      for (const auto &value : *column_values) values += (values.empty() ? "" : ",") + value.str();
      issue("tmem_nonuniform_alloc_size",
            "allocation lanes use different nCols values (" + values + "; undefined behavior)");
      continue;
    }
    const auto columns = std::optional<Integer>(*column_values->begin());
    // PTX ISA tcgen05.alloc, Table 58: non-exclusive nCols is a power of two in [32, 512];
    // exclusive nCols is a multiple of 32 in [32, 512] (sm_100, sm_103, sm_110) or [32, 576]
    // (sm_107). "Specifying a value of nCols other than those shown results in undefined
    // behavior."
    const bool exclusive = std::find(instruction.modifiers.begin(), instruction.modifiers.end(),
                                     "exclusive") != instruction.modifiers.end();
    if (!exclusive && (*columns < 32 || *columns > 512 || (*columns & (*columns - 1)) != 0)) {
      issue("tmem_invalid_alloc_size",
            "allocation nCols=" + columns->str() +
                " is not a Table 58 value for a non-exclusive allocation (a power of two in [32, 512]; "
                "undefined behavior)");
      continue;
    }
    if (exclusive) {
      const auto target = TargetArchitecture(facts.module());
      const bool sm107 = target.starts_with("sm_107");
      const bool sm100 = target.starts_with("sm_100") || target.starts_with("sm_103") ||
                         target.starts_with("sm_110");
      if (*columns < 32 || *columns % 32 != 0 || *columns > 576 || (sm100 && *columns > 512)) {
        issue("tmem_invalid_alloc_size",
              "exclusive allocation nCols=" + columns->str() + " is not a Table 58 value on target " + target +
                  " (undefined behavior)");
        continue;
      }
      issue(*columns > 512 && !sm107 ? "tmem_exclusive_alloc_size_target" : "tmem_exclusive_alloc_unsupported",
            "exclusive Tensor Memory allocation is not modeled");
      continue;
    }
    if (*slot % 4 != 0) {
      issue("tmem_misaligned_alloc_slot", "allocation result slot 0x" +
                                              Hex(*slot) +
                                              " is not 4-byte aligned");
      continue;
    }
    result.allocations.push_back(
        {key, atom.site, *slot, columns->convert_to<std::uint32_t>(), *group});
  }
}
// Operands are classified by ResolvePointer; the integer partner of a pointer
// (the Integer alternative of ResolveExpression) is read only where the result
// uses it. This returns what resolving both operands eagerly would return:
// every skipped lookup is a pure const read whose result cannot change the
// return value. An operand classified as a pointer is exactly one
// whose ResolveExpression is a TmemPointer, so it has no Integer alternative
// and is never read as a partner.
// `zero_based(a)`: allocation a starts at TMEM address 0 (lane 0, column 0: it holds all 512
// columns, or an assumed equality fixed its address to 0), so a pointer's encoded offset is its
// exact address and bitwise operations on it are exact.
// Registers whose 32-bit value is an exact integer read from TMEM pointer bits that the plain
// execution does not know (DerivedInteger), e.g. the lane field `p & 0xFFFF0000` of a pointer
// into an allocation whose start column is unknown.
using DerivedMap = std::unordered_map<std::string_view, std::uint32_t>;
// `slack(a)`: the largest start column allocation a can have, or none when unknown. The
// address tcgen05.alloc writes is the first column of its allocation in lane 0 (an allocation
// holds all 128 lanes of its columns, PTX ISA "Tensor Memory Allocation"), so it is a column c
// with c + nCols <= 512: slack is 512 - nCols, and 0 for a zero-based allocation.
using SlackFn = std::function<std::optional<std::uint32_t>(const TmemAllocationId &)>;
// Whether the address of `pointer` (base c + encoded offset, c <= slack) splits without carry
// into the lane bits of the offset and the column c + low 16 bits of the offset: then its bits
// 31-16 are those of the offset, whatever c is, and its bits 15-0 are c plus those of the offset.
bool NoColumnCarry(const TmemPointer &pointer, const SlackFn &slack) {
  const auto s = slack(pointer.allocation);
  return s && (pointer.encoded_offset & 0xffffU) + *s <= 0xffffU;
}
std::optional<TmemPointer> CopyPointer(const FactSource &facts,
                                       const RecordView &execution,
                                       const PointerMap &pointers,
                                       const DerivedMap &derived,
                                       const std::function<bool(const TmemAllocationId &)> &zero_based,
                                       const SlackFn &slack) {
  const auto &instruction =
      facts.function().instructions[execution.instruction_id()];
  if (instruction.operands.size() < 2 ||
      (instruction.opcode != "mov" && instruction.opcode != "cvt" &&
       instruction.opcode != "add" && instruction.opcode != "sub" &&
       instruction.opcode != "selp" && instruction.opcode != "and" &&
       instruction.opcode != "xor" && instruction.opcode != "or" &&
       instruction.opcode != "mad"))
    return {};
  const auto operand = [&](std::size_t i) {
    return facts.module().view(instruction.operands[i]);
  };
  const auto classify = [&](std::size_t i) {
    return ResolvePointer(facts, execution, operand(i), pointers);
  };
  const auto partner = [&](std::size_t i) -> std::optional<Integer> {
    const auto value =
        ResolveExpression(facts, execution, operand(i), pointers);
    if (const auto *integer = std::get_if<Integer>(&value))
      return *integer;
    if (const auto found = derived.find(TrimSpace(operand(i))); found != derived.end())
      return Integer(found->second);
    return {};
  };
  const auto integer32 = [](std::string_view type) {
    return type == "b32" || type == "u32" || type == "s32";
  };
  const auto &modifiers = instruction.modifiers;
  if ((instruction.opcode == "mov" && !modifiers.empty() &&
       std::all_of(modifiers.begin(), modifiers.end(), integer32)) ||
      (instruction.opcode == "cvt" && modifiers.size() == 2 &&
       std::all_of(modifiers.begin(), modifiers.end(), integer32))) {
    if (auto pointer = classify(1))
      return pointer;
  }
  // mad.lo.{u32,s32} d, a, b, c (PTX ISA: d = the low 32 bits of a * b + c): with a pointer c and
  // known integers a and b, d is c moved by a * b, exactly as add.{u32,s32} d, c, a * b
  // (AddEncoded wraps modulo 2^32 as the low half does). A pointer in a or b gives none.
  if (instruction.opcode == "mad") {
    if (instruction.operands.size() != 4 || modifiers.size() != 2 || modifiers[0] != "lo" ||
        (modifiers[1] != "u32" && modifiers[1] != "s32") || classify(1) || classify(2))
      return {};
    const auto addend = classify(3);
    if (!addend) return {};
    const auto a = partner(1), b = partner(2);
    if (!a || !b) return {};
    return addend->AddEncoded(*a * *b);
  }
  if (instruction.operands.size() < 3 || modifiers.size() != 1)
    return {};
  const auto left = classify(1), right = classify(2);
  const auto *lp = left ? &*left : nullptr;
  const auto *rp = right ? &*right : nullptr;
  if ((instruction.opcode == "xor" || instruction.opcode == "and") && modifiers[0] == "b32") {
    const bool exclusive = instruction.opcode == "xor";
    for (const auto &[pointer, other] :
         {std::pair{lp, std::size_t{2}}, std::pair{rp, std::size_t{1}}}) {
      if (!pointer || (other == 2 ? rp : lp))
        continue;
      if (const auto integer = partner(other)) {
        const auto mask = (*integer & Integer(0xffffffffU)).convert_to<std::uint32_t>();
        // Preserve the allocation when xor changes only subword-selector bits,
        // or and clears only bits among the low five.
        if (exclusive ? (mask & 0x3fffffffU) == 0 : (mask & 0xffffffe0U) == 0xffffffe0U)
          return TmemPointer{pointer->allocation,
                             exclusive ? pointer->encoded_offset ^ mask : pointer->encoded_offset & mask};
      }
    }
  }
  // In a zero-based allocation an address is its encoded offset: and, or and xor with an integer,
  // and or of two addresses of the allocation, give the address the bits name (the lane/column
  // recombination (a & 0xFFFF0000) | (b & 0xFFFF) of CuTe DSL). Where these bits are no TMEM
  // address of the allocation, the use is decoded and rejected (DecodeTmemAddress).
  if ((instruction.opcode == "and" || instruction.opcode == "or" || instruction.opcode == "xor") &&
      integer32(modifiers[0])) {
    const auto combine = [&](std::uint32_t x, std::uint32_t y) {
      return instruction.opcode == "and" ? x & y : instruction.opcode == "or" ? x | y : x ^ y;
    };
    if (lp && rp && lp->allocation == rp->allocation && instruction.opcode == "or" && zero_based(lp->allocation))
      return TmemPointer{lp->allocation, combine(lp->encoded_offset, rp->encoded_offset)};
    for (const auto &[pointer, other] :
         {std::pair{lp, std::size_t{2}}, std::pair{rp, std::size_t{1}}}) {
      if (!pointer || (other == 2 ? rp : lp))
        continue;
      const auto integer = partner(other);
      if (!integer)
        continue;
      const auto k = (*integer & Integer(0xffffffffU)).convert_to<std::uint32_t>();
      if (zero_based(pointer->allocation))
        return TmemPointer{pointer->allocation, combine(pointer->encoded_offset, k)};
      // Unknown start column c (NoColumnCarry): the address is (offset bits 31-16) | (c + offset
      // bits 15-0). An and keeping all of bits 15-0, or an or/xor changing none of them, acts on
      // the lane bits only, so the result is the allocation's address with the combined offset.
      // (An and clearing all of bits 15-0 is an integer: DerivedInteger.)
      if (NoColumnCarry(*pointer, slack) &&
          (instruction.opcode == "and" ? (k & 0xffffU) == 0xffffU : (k & 0xffffU) == 0))
        return TmemPointer{pointer->allocation, combine(pointer->encoded_offset, k)};
    }
  }
  if ((instruction.opcode == "add" || instruction.opcode == "sub") &&
      (modifiers[0] == "u32" || modifiers[0] == "s32")) {
    // Each case needs exactly one pointer side: the other one must have an
    // Integer alternative.
    if (lp && !rp) {
      if (const auto ri = partner(2))
        return lp->AddEncoded(instruction.opcode == "sub" ? Integer(-*ri) : *ri);
    } else if (instruction.opcode == "add" && rp && !lp) {
      if (const auto li = partner(1))
        return rp->AddEncoded(*li);
    }
  }
  if (instruction.opcode == "selp" && integer32(modifiers[0]) && lp && rp &&
      *lp == *rp)
    return *lp;
  // selp d, a, b, c with c known in this lane's record: d is the selected operand, so the pointer
  // when that operand is one (e.g. `selp d, published_taddr, 0, p`); the other operand's integer
  // is the executed value itself, which needs no pointer. O(1).
  if (instruction.opcode == "selp" && integer32(modifiers[0]) && instruction.operands.size() == 4 && (lp || rp))
    if (const auto *condition = facts.Value(execution, TrimSpace(operand(3))))
      if (const auto *taken = std::get_if<bool>(condition))
        if (const auto *chosen = *taken ? lp : rp) return *chosen;
  return {};
}
// The exact 32-bit value of an instruction's destination computed from TMEM pointer bits that
// the plain execution does not hold: `p & m` with m clearing bits 15-0 of a pointer into an
// allocation without column carry (NoColumnCarry: the value is offset & m for every start
// column), and 32-bit integer arithmetic on such values with known integers. None otherwise.
// O(operands) per instruction.
std::optional<std::uint32_t> DerivedInteger(const FactSource &facts, const RecordView &execution,
                                            const PointerMap &pointers, const DerivedMap &derived,
                                            const SlackFn &slack) {
  const auto &instruction = facts.function().instructions[execution.instruction_id()];
  const auto &modifiers = instruction.modifiers;
  const auto integer32 = [](std::string_view type) {
    return type == "b32" || type == "u32" || type == "s32";
  };
  if (instruction.destinations.size() != 1 || instruction.operands.size() < 2 || modifiers.empty() ||
      !std::all_of(modifiers.begin(), modifiers.end(), integer32))
    return {};
  const auto &op = instruction.opcode;
  const bool unary = (op == "mov" && modifiers.size() == 1) || (op == "cvt" && modifiers.size() == 2);
  const bool binary = modifiers.size() == 1 && instruction.operands.size() == 3 &&
                      (op == "add" || op == "sub" || op == "and" || op == "or" || op == "xor" ||
                       (op == "shl" && modifiers[0] == "b32") ||
                       (op == "shr" && (modifiers[0] == "b32" || modifiers[0] == "u32")));
  if (!unary && !binary)
    return {};
  const auto operand = [&](std::size_t i) { return TrimSpace(facts.module().view(instruction.operands[i])); };
  struct Value { std::optional<std::uint32_t> integer; std::optional<TmemPointer> pointer; bool derived = false; };
  const auto read = [&](std::size_t i) {
    Value value;
    const auto token = operand(i);
    if (const auto found = derived.find(token); found != derived.end()) {
      value.integer = found->second;
      value.derived = true;
    } else if (const auto pointer = ResolvePointer(facts, execution, token, pointers)) {
      value.pointer = pointer;
      // A zero-based allocation's address is its encoded offset.
      if (slack(pointer->allocation) == 0U) {
        value.integer = pointer->encoded_offset;
        value.derived = true;
      }
    } else if (const auto known = Known(facts, execution, token)) {
      value.integer = (*known & Integer(0xffffffffU)).convert_to<std::uint32_t>();
    }
    return value;
  };
  const auto a = read(1);
  if (unary)
    return a.derived ? a.integer : std::nullopt;
  const auto b = read(2);
  if (op == "and" && (a.pointer || b.pointer) && !(a.pointer && b.pointer) && !a.derived && !b.derived) {
    const auto &pointer = a.pointer ? *a.pointer : *b.pointer;
    const auto &mask = a.pointer ? b.integer : a.integer;
    if (mask && (*mask & 0xffffU) == 0 && NoColumnCarry(pointer, slack))
      return pointer.encoded_offset & *mask;
    return {};
  }
  if (!a.integer || !b.integer || !(a.derived || b.derived))
    return {};
  const auto x = *a.integer, y = *b.integer;
  if (op == "add") return x + y;
  if (op == "sub") return x - y;
  if (op == "and") return x & y;
  if (op == "or") return x | y;
  if (op == "xor") return x ^ y;
  if (op == "shl") return y >= 32 ? 0U : x << y;
  return y >= 32 ? 0U : x >> y; // shr.b32 / shr.u32: logical
}
// `execution` is the record's metadata; `values` reads it with its values,
// only for a 4-byte shared load.
// A shared load that may read published TMEM pointers: 32-bit elements, one destination per
// element (ld.shared.b32, or .v2/.v4 of 32-bit elements: element k reads the slot at the address
// plus 4k; CuTe DSL kernels read the published pointer as one element of a v4 load).
bool SharedSlotWidth(const Instruction &instruction) {
  const auto count = instruction.destinations.size();
  return (count == 1 || count == 2 || count == 4) && instruction.memory_width == 4 * count;
}
// The address of a shared load's first element (SharedSlotWidth), when the load qualifies.
std::optional<Integer> SharedLoadSlot(const FactSource &facts,
                                      const RecordView &execution,
                                      const std::function<RecordView()> &values) {
  const auto &instruction =
      facts.function().instructions[execution.instruction_id()];
  if ((instruction.opcode != "ld" && instruction.opcode != "ldu") ||
      (instruction.semantics.memory_space != "shared" &&
       instruction.semantics.memory_space != "shared.cta") ||
      instruction.semantics.memory_mode != "read" ||
      !SharedSlotWidth(instruction) || instruction.operands.size() < 2)
    return {};
  const PointerMap empty;
  auto value = ResolveExpression(
      facts, values(), Strip(facts.module().view(instruction.operands[1])),
      empty);
  if (const auto *integer = std::get_if<Integer>(&value))
    return *integer;
  return {};
}
// Whether some operand after the first names a pointer register, itself or as
// its split base: otherwise CopyPointer classifies no pointer, reads no value
// and returns nothing.
bool NamesPointer(const FactSource &facts, const Instruction &instruction,
                  const PointerMap &pointers, const DerivedMap &derived) {
  for (std::size_t k = 1; k < instruction.operands.size(); ++k) {
    const auto token = TrimSpace(facts.module().view(instruction.operands[k]));
    if (pointers.contains(token) || derived.contains(token)) return true;
    if (const auto split = SplitAddress(token); split && pointers.contains(std::string_view(split->first))) return true;
  }
  return false;
}
RecordView LaneRecords::Operand(std::size_t pos, std::string_view operand) {
  if (expanded_) return Meta(pos);
  const auto token = Strip(operand);
  slice_.clear();
  if (const auto reg = facts_.Reg(token)) slice_.push_back(*reg);
  if (const auto split = SplitAddress(token))
    if (const auto reg = facts_.Reg(split->first); reg && std::find(slice_.begin(), slice_.end(), *reg) == slice_.end())
      slice_.push_back(*reg);
  std::sort(slice_.begin(), slice_.end());
  operand_ = facts_.ReadSlice({lane_, pos}, slice_);
  return operand_.view();
}
class LocalPointerSpills {
public:
  struct Object { std::string symbol; std::vector<std::uint32_t> scope; Integer size; };
  // The function's .local declarations, the spill objects (one scan per analysis).
  static std::vector<Object> Objects(const FactSource &facts) {
    static const std::regex declaration(R"(^\s*\.local\s+(?:\.align\s+\d+\s+)?\.([bus]\d+)\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\[(\d+)\])?\s*;?\s*$)");
    std::vector<Object> objects;
    for (const auto &d : facts.function().directives) {
      auto text=std::string(facts.module().view(d.source)); std::smatch match;
      if (std::regex_match(text,match,declaration)) {
        const auto width=std::stoul(match[1].str().substr(1))/8;
        const Integer count=match[3].matched?Integer(match[3].str()):Integer(1);
        objects.push_back({match[2].str(),d.scope,width*count});
      }
    }
    return objects;
  }
private:
  struct Address { std::size_t object; Integer offset; };
  const FactSource &facts;
  const std::vector<Object> &objects;
  std::map<std::string,Address> registers;
  std::map<std::pair<std::size_t,Integer>,std::pair<TmemPointer,unsigned>> bytes;
  std::optional<Address> Resolve(std::string_view text,const Instruction &instruction) const {
    auto split=SplitAddress(Strip(text)); if (!split) return {};
    auto found=registers.find(split->first);
    if (found!=registers.end()) { auto address=found->second; address.offset+=split->second; return address; }
    std::optional<Address> result;
    for (std::size_t k=0;k<objects.size();++k) {
      const auto &object=objects[k];
      if (object.symbol==split->first && object.scope.size()<=instruction.scope.size() &&
          std::equal(object.scope.begin(),object.scope.end(),instruction.scope.begin()) &&
          (!result || objects[result->object].scope.size()<object.scope.size())) result=Address{k,split->second};
    }
    return result;
  }
public:
  LocalPointerSpills(const FactSource &f, const std::vector<Object> &spill_objects) : facts(f), objects(spill_objects) {}
  // `e` is the record's metadata; `values` reads the record with its values.
  PointerMap Step(const RecordView &e,const std::function<RecordView()> &values,const PointerMap &pointers) {
    if (objects.empty()) return {};
    const auto &i=facts.function().instructions[e.instruction_id()];
    std::vector<std::string_view> ops;
    for (auto operand : i.operands) ops.push_back(TrimSpace(facts.module().view(operand)));
    PointerMap recovered;
    if (i.semantics.memory_space=="generic" &&
        (i.semantics.memory_mode=="write" || i.semantics.memory_mode=="atomic")) bytes.clear();
    const bool local=std::find(i.modifiers.begin(),i.modifiers.end(),"local")!=i.modifiers.end();
    if ((i.opcode=="ld" || i.opcode=="st") && local && ops.size()==2) {
      const bool store=i.opcode=="st";
      auto address=Resolve(ops[store?0:1],i); const auto width=i.memory_width;
      const bool valid=address && width && address->offset>=0 && address->offset+*width<=objects[address->object].size;
      if (store) {
        if (!valid) bytes.clear();
        else {
          for (unsigned k=0;k<*width;++k) bytes.erase({address->object,address->offset+k});
          auto text=ops[1]; if (text.starts_with('{') && text.ends_with('}')) text=text.substr(1,text.size()-2);
          std::vector<std::string_view> parts;
          for (;;) { auto comma=text.find(','); parts.push_back(TrimSpace(text.substr(0,comma))); if (comma==text.npos) break; text.remove_prefix(comma+1); }
          if (*width==4*parts.size())
            for (std::size_t k=0;k<parts.size();++k) {
              const auto value=ResolveExpression(facts,values(),parts[k],pointers);
              if (const auto *pointer=std::get_if<TmemPointer>(&value))
                for (unsigned byte=0;byte<4;++byte) bytes[{address->object,address->offset+4*k+byte}]={*pointer,byte};
            }
        }
      } else if (valid && *width==4*i.destinations.size())
        for (std::size_t k=0;k<i.destinations.size();++k) {
          auto base=bytes.find({address->object,address->offset+4*k}); if (base==bytes.end()) continue;
          bool intact=true;
          for (unsigned byte=0;byte<4;++byte) {
            auto part=bytes.find({address->object,address->offset+4*k+byte});
            intact &= part!=bytes.end() && part->second==std::pair{base->second.first,byte};
          }
          if (intact) recovered[i.destinations[k]]=base->second.first;
        }
    }
    std::optional<Address> propagated;
    const auto &mods=i.modifiers;
    if (ops.size()>=2 && i.destinations.size()==1) {
      if ((i.opcode=="mov" && mods.size()==1 && (mods[0]=="b64" || mods[0]=="u64" || mods[0]=="s64")) ||
          (i.opcode=="cvta" && local && std::find(mods.begin(),mods.end(),"u64")!=mods.end())) propagated=Resolve(ops[1],i);
      else if ((i.opcode=="add" || i.opcode=="sub") && ops.size()==3 && mods.size()==1 && (mods[0]=="u64" || mods[0]=="s64")) {
        // The other operand's value is read only once one operand is a tracked address: an
        // add of two untracked registers (a global pointer plus an offset) reads no value, so
        // class mode logs no question about it (the result is the same either way).
        auto base=Resolve(ops[1],i); std::optional<Integer> delta;
        if (base) delta=Known(facts,values(),ops[2]);
        else if (i.opcode=="add") { base=Resolve(ops[2],i); if (base) delta=Known(facts,values(),ops[1]); }
        if (base && delta) { base->offset+=i.opcode=="sub"?Integer(-*delta):*delta; propagated=base; }
      }
    }
    for (const auto &dest : i.destinations) { registers.erase(dest); if (propagated) registers.emplace(dest,*propagated); }
    return recovered;
  }
};
TmemProvenanceIndex BuildProvenance(const CtaFacts &facts, ExpansionSite site,
                                    const Atoms &atoms,
                                    const TmemAnalysisOptions &options) {
  const auto &function = facts.function();
  TmemProvenanceIndex result;
  result.facts = &facts;
  result.positioned = site == ExpansionSite::Tmem;
  AllocationRecords(facts, atoms, options, result);
  std::map<TmemAllocationId, const TmemAllocation *> by_site;
  std::map<Integer, std::vector<const TmemAllocation *>> by_slot;
  for (const auto &allocation : result.allocations) {
    by_site.emplace(allocation.identifier, &allocation);
    by_slot[allocation.shared_slot].push_back(&allocation);
  }
  std::vector<std::vector<std::string>> referenced_registers(
      function.instructions.size());
  for (const auto &instruction : function.instructions) {
    if (instruction.opcode != "tcgen05" && instruction.opcode != "cvt")
      continue;
    auto &names = referenced_registers[instruction.id];
    names = instruction.registers;
    for (const auto &operand : instruction.operands) {
      if (auto split = SplitAddress(Strip(facts.module().view(operand)));
          split &&
          std::find(names.begin(), names.end(), split->first) == names.end())
        names.push_back(split->first);
    }
  }
  std::set<TmemPublicationRead> reads;
  std::set<TmemLifetimeIssue> issues(result.issues.begin(),
                                     result.issues.end());
  const auto spill_objects = LocalPointerSpills::Objects(facts);
  // Records the walk below cannot change and that read nothing (`inert` instructions, without an
  // assumed equality) are skipped. A pointer enters `pointers` only at a destination of a 4-byte
  // shared load (SharedLoadSlot), of a local load, or of an instruction one of whose operands
  // after the first (or its split base) names a pointer (CopyPointer needs NamesPointer). So the
  // closure `holders` of those destinations under naming contains every key `pointers` ever has.
  // An instruction that is none of these loads, no tcgen05 or cvt (the snapshot), no TMEM
  // lifetime operation (the allocation sites) and has no destination in `holders` (nor, with a
  // destination, an operand naming one) then changes nothing: NamesPointer is false, no slot
  // applies, and erasing its destinations erases nothing. Only without spill objects (their
  // walk reads every record). O(instructions x operands x closure rounds), once.
  std::vector<bool> inert(function.instructions.size());
  if (spill_objects.empty()) {
    const auto shared_slot_load = [](const Instruction &i) {
      return (i.opcode == "ld" || i.opcode == "ldu") &&
             (i.semantics.memory_space == "shared" || i.semantics.memory_space == "shared.cta") &&
             i.semantics.memory_mode == "read" && SharedSlotWidth(i) && i.operands.size() >= 2;
    };
    const auto local_load = [](const Instruction &i) {
      return i.opcode == "ld" && i.semantics.memory_space == "local";
    };
    std::vector<std::vector<std::string_view>> names(function.instructions.size());
    for (const auto &instruction : function.instructions)
      for (std::size_t k = 1; k < instruction.operands.size(); ++k) {
        const auto token = TrimSpace(facts.module().view(instruction.operands[k]));
        names[instruction.id].push_back(token);
        if (const auto split = SplitAddress(token)) names[instruction.id].push_back(split->first);
      }
    std::unordered_set<std::string_view> holders;
    for (const auto &instruction : function.instructions)
      if (shared_slot_load(instruction) || local_load(instruction))
        holders.insert(instruction.destinations.begin(), instruction.destinations.end());
    const auto names_holder = [&](const Instruction &instruction) {
      return std::any_of(names[instruction.id].begin(), names[instruction.id].end(),
                         [&](std::string_view name) { return holders.contains(name); });
    };
    for (bool grown = true; grown;) {
      grown = false;
      for (const auto &instruction : function.instructions)
        if (!instruction.destinations.empty() && names_holder(instruction))
          for (const auto &destination : instruction.destinations) grown |= holders.insert(destination).second;
    }
    for (const auto &instruction : function.instructions)
      inert[instruction.id] =
          !shared_slot_load(instruction) && !local_load(instruction) && instruction.opcode != "tcgen05" &&
          instruction.opcode != "cvt" && instruction.semantics.category != "tmem_lifetime" &&
          std::none_of(instruction.destinations.begin(), instruction.destinations.end(),
                       [&](const std::string &destination) { return holders.contains(destination); }) &&
          (instruction.destinations.empty() || !names_holder(instruction));
  }
  // Zero-based allocations (all 512 columns, or an assumed equality fixed the address to 0)
  // start at column 0; any other allocation of n columns starts at a column c <= 512 - n.
  // O(allocations) per query; allocations are few.
  const std::function<bool(const TmemAllocationId &)> zero_based = [&](const TmemAllocationId &id) {
    if (result.zero_based_allocations.contains(id)) return true;
    return std::any_of(result.allocations.begin(), result.allocations.end(),
                       [&](const TmemAllocation &a) { return a.identifier == id && a.columns == 512; });
  };
  const SlackFn slack = [&](const TmemAllocationId &id) -> std::optional<std::uint32_t> {
    if (zero_based(id)) return 0U;
    for (const auto &a : result.allocations)
      if (a.identifier == id && a.columns <= 512) return 512U - a.columns;
    return std::nullopt;
  };
  // shfl.sync (PTX ISA: "Exchange a register between threads of a warp"): its result in a
  // lane is the source register of its source lane at the same collective. The pointer each
  // lane's walk held in the source register at a shuffle occurrence, by (warp, instruction,
  // occurrence, lane id): the pairing of the value view's shuffles (ShuffleKey). Only operands
  // holding a pointer are kept. O(shuffle records with a pointer operand).
  std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint64_t, std::uint32_t>, TmemPointer> shuffled;
  std::size_t count = 0;
  for (std::size_t index = 0; index < facts.LaneCount(); ++index) {
    const auto lane = facts.Lane(index);
    const auto warp = facts.Warp(lane);
    PointerMap pointers;
    DerivedMap derived;
    LocalPointerSpills spills(facts, spill_objects);
    std::map<Integer, const TmemAllocation *> local_slots;
    LaneRecords records(facts, lane, site);
    for (std::size_t pos = 0; pos < records.size(); ++pos) {
      Poll(options, count);
      const auto execution = records.Meta(pos);
      if (inert[execution.instruction_id()] && !execution.assumed_equality())
        continue;
      const std::function<RecordView()> values = [&] { return records.Values(pos); };
      const auto &instruction =
          function.instructions[execution.instruction_id()];
      if ((instruction.opcode == "tcgen05" || instruction.opcode == "cvt") && !pointers.empty()) {
        TmemProvenanceIndex::Snapshot snapshot;
        for (const auto &name : referenced_registers[instruction.id]) {
          if (auto found = pointers.find(name); found != pointers.end())
            snapshot.emplace_back(found->first, found->second);
        }
        if (!snapshot.empty()) {
          result.register_state_before.emplace(*execution.ref(), std::move(snapshot));
        }
      }
      if (instruction.opcode == "tcgen05" && !derived.empty()) {
        // An MMA's descriptors are resolved through their definitions (Resources::FixedBits), which
        // read the registers they combine at the MMA: it keeps every derived register (few: only
        // values computed from TMEM pointer bits; one issuing lane per MMA). Other tcgen05
        // instructions keep the registers they name.
        TmemProvenanceIndex::DerivedSnapshot snapshot;
        if (instruction.semantics.operation == "mma")
          snapshot.assign(derived.begin(), derived.end());
        else
          for (const auto &name : referenced_registers[instruction.id])
            if (auto found = derived.find(name); found != derived.end())
              snapshot.emplace_back(found->first, found->second);
        if (!snapshot.empty())
          result.derived_before.emplace(*execution.ref(), std::move(snapshot));
      }
      const TmemAllocationId key{warp, instruction.id,
                                 execution.occurrence()};
      if (auto allocation = by_site.find(key); allocation != by_site.end())
        local_slots[allocation->second->shared_slot] = allocation->second;
      if (execution.assumed_equality() && execution.assumed_equality()->second == 0)
        if (auto p = pointers.find(execution.assumed_equality()->first);
            p != pointers.end() && p->second.encoded_offset == 0)
          result.zero_based_allocations.insert(p->second.allocation);
      const auto recovered=spills.Step(execution,values,pointers);
      if (instruction.opcode=="ld" && instruction.semantics.memory_space=="local") {
        for (const auto &dest : instruction.destinations) {
          pointers.erase(dest);
          derived.erase(dest);
          if (auto found=recovered.find(dest);found!=recovered.end()) pointers.emplace(dest,found->second);
        }
        continue;
      }
      if (instruction.destinations.empty())
        continue;
      // shfl.sync d[|p], a, b, c, membermask: d is a's value in the source lane (ShuffleSource,
      // the executor's lane arithmetic; an invalid lane reads its own a). d is the TMEM pointer P
      // when this lane's a is P and the source lane's a at the same shuffle (published above in
      // its own walk, which precedes this lane's) is P too; or when the source is this lane.
      // A source outside membermask (undefined result), an unknown selector or mask, or a source
      // lane not walked yet gives d no pointer. The predicate p is never a pointer.
      if (instruction.opcode == "shfl" && Has(instruction, "sync")) {
        std::optional<TmemPointer> shuffled_pointer;
        if (!pointers.empty() && instruction.operands.size() == 5)
          if (const auto at = execution.ref()) {
            const auto record = values();
            if (const auto own = ResolvePointer(facts, record, facts.module().view(instruction.operands[1]), pointers)) {
              const auto lane_id = facts.LaneId(lane);
              shuffled.insert_or_assign({warp, instruction.id, execution.occurrence(), lane_id}, *own);
              try {
                if (!ShuffleSourceUndefined(facts, *at)) {
                  const auto source = ShuffleSource(facts, *at).first;
                  if (source == lane_id) shuffled_pointer = *own;
                  else if (const auto found = shuffled.find({warp, instruction.id, execution.occurrence(), source});
                           found != shuffled.end() && found->second == *own)
                    shuffled_pointer = *own;
                }
              } catch (const std::invalid_argument &) {
              }
            }
          }
        for (const auto &destination : instruction.destinations) {
          pointers.erase(destination);
          derived.erase(destination);
        }
        if (shuffled_pointer) pointers[instruction.destinations.front()] = *shuffled_pointer;
        continue;
      }
      const auto loaded_slot = SharedLoadSlot(facts, execution, values);
      // A vector load (SharedSlotWidth): element k reads the slot at the address plus 4k, and
      // only its destination receives that slot's pointer.
      if (loaded_slot && instruction.destinations.size() > 1) {
        std::vector<std::optional<TmemPointer>> elements(instruction.destinations.size());
        bool any = false;
        for (std::size_t k = 0; k < elements.size(); ++k) {
          const Integer at = *loaded_slot + Integer(4 * k);
          const auto slot = by_slot.find(at);
          if (slot == by_slot.end()) continue;
          any = true;
          const TmemAllocation *selected = nullptr;
          bool provisional = false;
          if (auto local = local_slots.find(at); local != local_slots.end()) selected = local->second;
          const auto &choices = slot->second;
          if (!selected && choices.size() == 1) selected = choices.front();
          if (!selected && choices.size() > 1) {
            if (auto resolved = options.publication_resolution.find(key);
                resolved != options.publication_resolution.end())
              for (const auto *choice : choices)
                if (choice->identifier == resolved->second) selected = choice;
            if (!selected && options.allow_ambiguous_publications) {
              selected = choices.front();
              provisional = true;
            }
          }
          if (selected) {
            elements[k] = TmemPointer{selected->identifier, 0};
            if (!provisional) reads.insert({Site(facts, warp, execution), selected->identifier});
          } else
            issues.insert({"tmem_ambiguous_publication_slot",
                           "shared slot 0x" + Hex(at) + " is reused by " + std::to_string(choices.size()) +
                               " allocation occurrences; this cross-warp load has no unique producer",
                           Site(facts, warp, execution)});
        }
        if (any) {
          for (std::size_t k = 0; k < elements.size(); ++k) {
            const auto &destination = instruction.destinations[k];
            derived.erase(destination);
            if (elements[k]) pointers[destination] = *elements[k];
            else pointers.erase(destination);
          }
          continue;
        }
      }
      std::optional<TmemPointer> propagated;
      std::optional<std::uint32_t> derived_value;
      auto slot = loaded_slot && instruction.destinations.size() == 1 ? by_slot.find(*loaded_slot) : by_slot.end();
      if (slot != by_slot.end()) {
        const TmemAllocation *selected = nullptr;
        bool provisional = false;
        if (auto local = local_slots.find(*loaded_slot);
            local != local_slots.end())
          selected = local->second;
        const auto &choices = slot->second;
        if (!selected && choices.size() == 1)
          selected = choices.front();
        if (!selected && choices.size() > 1) {
          if (auto resolved = options.publication_resolution.find(key);
              resolved != options.publication_resolution.end()) {
            for (const auto *choice : choices)
              if (choice->identifier == resolved->second)
                selected = choice;
          }
          if (!selected && options.allow_ambiguous_publications) {
            selected = choices.front();
            provisional = true;
          }
        }
        if (selected) {
          propagated = TmemPointer{selected->identifier, 0};
          if (!provisional)
            reads.insert({Site(facts, warp, execution),
                          selected->identifier});
        } else {
          issues.insert({"tmem_ambiguous_publication_slot",
                         "shared slot 0x" + Hex(*loaded_slot) +
                             " is reused by " + std::to_string(choices.size()) +
                             " allocation occurrences; this cross-warp load "
                             "has no unique producer",
                         Site(facts, warp, execution)});
        }
      } else if ((!pointers.empty() || !derived.empty()) && NamesPointer(facts, instruction, pointers, derived)) {
        const auto record = values();
        propagated = CopyPointer(facts, record, pointers, derived, zero_based, slack);
        if (!propagated) derived_value = DerivedInteger(facts, record, pointers, derived, slack);
      }
      for (const auto &destination : instruction.destinations) {
        if (propagated)
          pointers[destination] = *propagated;
        else
          pointers.erase(destination);
        if (derived_value)
          derived[destination] = *derived_value;
        else
          derived.erase(destination);
      }
    }
  }
  result.publication_reads.assign(reads.begin(), reads.end());
  result.issues.assign(issues.begin(), issues.end());
  return result;
}
std::vector<std::string_view> TmemOperands(const FactSource &facts,
                                           const Instruction &instruction) {
  std::vector<std::string_view> bracketed;
  for (const auto &range : instruction.operands) {
    const auto operand = TrimSpace(facts.module().view(range));
    if (operand.size() >= 2 && operand.front() == '[' && operand.back() == ']')
      bracketed.push_back(operand);
  }
  const auto &op = instruction.semantics.operation;
  if (bracketed.empty())
    return bracketed;
  if (op == "load")
    return {bracketed.back()};
  if (op == "store")
    return {bracketed.front()};
  if (op == "mma" || op == "cp" || op == "shift")
    return bracketed;
  return {};
}
struct LanePositions {
  std::uint32_t warp{};
  std::map<DynamicKey, std::size_t> positions;
};
std::vector<LanePositions>
RelevantPositions(const CtaFacts &facts,
                  const std::set<TmemAllocationId> &relevant,
                  const TmemAnalysisOptions &options) {
  std::vector<LanePositions> result;
  // The instructions of some relevant site: the others are never looked up.
  std::vector<bool> named(facts.function().instructions.size());
  for (const auto &key : relevant)
    if (key.instruction_index < named.size()) named[key.instruction_index] = true;
  std::size_t count = 0;
  for (std::size_t index = 0; index < facts.LaneCount(); ++index) {
    const auto trace = facts.Lane(index);
    auto &lane = result.emplace_back();
    lane.warp = facts.Warp(trace);
    for (std::size_t i = 0; i < facts.Size(trace); ++i) {
      Poll(options, count);
      const auto execution = facts.Meta({trace, i});
      if (named[execution.instruction_id()] && relevant.contains(
              {lane.warp, execution.instruction_id(), execution.occurrence()}))
        lane.positions.emplace(execution.Key(), i);
    }
  }
  return result;
}
bool Precedes(const std::vector<LanePositions> &positions,
              const TmemAtomSite &source, const TmemAtomSite &target) {
  if (source.warp != target.warp)
    return false;
  bool saw_target = false;
  for (const auto &lane : positions) {
    if (lane.warp != target.warp)
      continue;
    const auto to =
        lane.positions.find({target.instruction_index, target.occurrence});
    if (to == lane.positions.end())
      continue;
    saw_target = true;
    const auto from =
        lane.positions.find({source.instruction_index, source.occurrence});
    if (from == lane.positions.end() || from->second >= to->second)
      return false;
  }
  return saw_target;
}
std::map<TmemAtomSite, TmemAtomSite>
RetirementSites(const CtaFacts &facts, ExpansionSite site,
                const TmemAnalysisOptions &options) {
  const auto &function = facts.function();
  const auto tmem_async = InstructionFlags(function, TmemAsync);
  std::map<TmemAtomSite, std::set<std::optional<TmemAtomSite>>> candidates;
  std::size_t count = 0;
  for (std::size_t index = 0; index < facts.LaneCount(); ++index) {
    const auto lane = facts.Lane(index);
    const auto warp = facts.Warp(lane);
    std::vector<TmemAtomSite> loads, stores;
    LaneRecords records(facts, lane, site);
    for (std::size_t pos = 0; pos < records.size(); ++pos) {
      Poll(options, count);
      const auto execution = records.Meta(pos);
      if (!tmem_async[execution.instruction_id()])
        continue;
      const auto &operation = function.instructions[execution.instruction_id()].semantics.operation;
      if (operation == "load")
        loads.push_back(Site(facts, warp, execution));
      else if (operation == "store")
        stores.push_back(Site(facts, warp, execution));
      else if (operation == "wait_load" || operation == "wait_store") {
        auto &pending = operation == "wait_load" ? loads : stores;
        if (!pending.empty()) {
          const auto site = Site(facts, warp, execution);
          for (const auto &item : pending)
            candidates[item].insert(site);
          pending.clear();
        }
      }
    }
    for (const auto &pending : loads)
      candidates[pending].insert(std::nullopt);
    for (const auto &pending : stores)
      candidates[pending].insert(std::nullopt);
  }
  std::map<TmemAtomSite, TmemAtomSite> result;
  for (const auto &[site, waits] : candidates)
    if (waits.size() == 1 && *waits.begin())
      result.emplace(site, **waits.begin());
  return result;
}
} // namespace

std::string TmemAllocationId::ResourceName() const {
  return "tmem.alloc.W" + std::to_string(warp) + ".I" +
         std::to_string(instruction_index) + ".O" + std::to_string(occurrence);
}
std::optional<TmemPointer> TmemPointer::AddEncoded(const Integer &delta) const {
  const Integer value = (Integer(encoded_offset) + delta) & Integer(0xffffffffU);
  return TmemPointer{allocation, value.convert_to<std::uint32_t>()};
}
ResolvedTmemOperand
TmemProvenanceIndex::Resolve(std::uint32_t,
                             const RecordView &execution,
                             std::string_view operand, std::uint32_t) const {
  if (!facts)
    return {};
  const Snapshot *snapshot = nullptr;
  const auto kind = execution.kind();
  if (kind == RecordKind::Expanded ||
      (positioned && (kind == RecordKind::Full || kind == RecordKind::Slice)))
    if (const auto at = execution.ref())
      if (const auto found = register_state_before.find(*at); found != register_state_before.end())
        snapshot = &found->second;
  if (kind == RecordKind::Expanded ||
      (positioned && (kind == RecordKind::Full || kind == RecordKind::Slice)))
    if (const auto at = execution.ref())
      if (const auto found = derived_before.find(*at); found != derived_before.end()) {
        const auto token = Strip(operand);
        for (const auto &[reg, value] : found->second)
          if (reg == token)
            return Integer(value);
      }
  return ResolveExpression(
      *facts, execution, Strip(operand),
      [&](std::string_view name) -> std::optional<TmemPointer> {
        if (snapshot) {
          for (const auto &[reg, pointer] : *snapshot)
            if (reg == name)
              return pointer;
        }
        return {};
      });
}
ResolvedTmemOperand
TmemProvenanceIndex::Resolve(std::uint32_t warp,
                             const RecordView &execution,
                             std::size_t operand, std::uint32_t lane) const {
  if (!facts)
    return {};
  const auto &instruction =
      facts->function().instructions[execution.instruction_id()];
  if (operand >= instruction.operands.size())
    return {};
  return Resolve(warp, execution,
                 facts->module().view(instruction.operands[operand]), lane);
}
std::optional<TmemPointer>
TmemProvenanceIndex::NormalizeTaddr(const ResolvedTmemOperand &value) const {
  if (const auto *pointer = std::get_if<TmemPointer>(&value))
    return *pointer;
  if (const auto *integer = std::get_if<Integer>(&value);
      integer && allocations.size() == 1 &&
      (allocations.front().columns == 512 ||
       zero_based_allocations.contains(allocations.front().identifier)) && *integer >= 0 &&
      *integer <= std::numeric_limits<std::uint32_t>::max()) {
    return TmemPointer{allocations.front().identifier,
                       integer->convert_to<std::uint32_t>()};
  }
  return {};
}
const TmemAllocation *
TmemProvenanceIndex::AllocationById(TmemAllocationId id) const {
  const auto found = std::lower_bound(
      allocations.begin(), allocations.end(), id,
      [](const TmemAllocation &allocation, const TmemAllocationId &key) {
        return allocation.identifier < key;
      });
  return found != allocations.end() && found->identifier == id ? &*found
                                                               : nullptr;
}
// PTX ISA (Tensor Memory Allocation; tcgen05.alloc): the allocator writes the allocation's
// address to shared memory and chooses its first column; an allocation of nCols columns may
// start at any column c with c + nCols <= 512 (only an allocation of all 512 columns, or one an
// assumed equality fixed to 0, is known to start at column 0: NormalizeTaddr). A tcgen05
// operation whose taddr is a constant integer, not derived from the published address, in a CTA
// whose every allocation has an undetermined start is outside every allocation for a legal
// allocator choice (e.g. `mov 0` / `mov 128` as the address of a
// 256-column allocation). That is undefined behavior the executed record reaches, reported with
// its site; "may" refers to the allocator, not to the execution.
bool ConstantUnallocated(const TmemProvenanceIndex &provenance) {
  if (provenance.allocations.empty()) return false;
  for (const auto &allocation : provenance.allocations)
    if (allocation.columns >= 512 || provenance.zero_based_allocations.contains(allocation.identifier))
      return false;
  return true;
}
std::string ConstantUnallocatedMessage(const std::string &operation, const Integer &address,
                                       const TmemProvenanceIndex &provenance) {
  std::string columns;
  for (const auto &allocation : provenance.allocations)
    columns += (columns.empty() ? "" : ",") + std::to_string(allocation.columns);
  return "tcgen05." + operation + " uses the constant TMEM address 0x" + Hex(address) +
         ", not the address its allocation published; the CTA's allocation(s) of " + columns +
         " columns start at a column the allocator chooses, so the access is outside every "
         "allocation for a legal choice (undefined behavior)";
}
TmemLifetimeAnalysis AnalyzeTmemLifetimes(const CtaFacts &facts, ExpansionSite site,
                                          const TmemAnalysisOptions &options) {
  const auto &function = facts.function();
  const auto atoms = MakeAtoms(facts, site, options);
  TmemLifetimeAnalysis result;
  result.provenance = BuildProvenance(facts, site, atoms, options);
  auto &provenance = result.provenance;
  std::set<TmemLifetimeIssue> issues(provenance.issues.begin(),
                                     provenance.issues.end());
  // PTX ISA tcgen05.alloc: "All tcgen05 instructions within a kernel must specify the same
  // value for the .cta_group qualifier." Decided over the analysed function's instructions;
  // the witness is the first instruction of each value. O(instructions).
  {
    std::array<const Instruction *, 3> first{};
    for (const auto &instruction : function.instructions) {
      if (instruction.opcode != "tcgen05") continue;
      for (const auto &modifier : instruction.modifiers)
        if (modifier == "cta_group::1" || modifier == "cta_group::2") {
          auto &slot = first[modifier.back() - '0'];
          if (!slot) slot = &instruction;
        }
    }
    if (first[1] && first[2]) {
      const auto *later = first[1]->line > first[2]->line ? first[1] : first[2];
      TmemAtomSite site{0, static_cast<std::uint32_t>(later->id), 0, later->line, later->opcode};
      issues.insert({"tcgen05_cta_group_mixed",
                     "tcgen05 instructions use .cta_group::1 (PTX line " + std::to_string(first[1]->line) +
                         ") and .cta_group::2 (PTX line " + std::to_string(first[2]->line) +
                         ") in one kernel (undefined behavior)",
                     site, true});
    }
  }
  std::set<TmemUse> uses;
  std::set<std::pair<TmemAtomSite, TmemAllocationId>> deallocations;
  std::map<TmemAllocationId, TmemAllocationId> deallocation_by_site;
  std::map<TmemAllocationId, std::set<TmemAtomSite>> dealloc_by_allocation;
  std::set<TmemOrderObligation> obligations;
  for (const auto &[key, atom] : atoms) {
    const auto &instruction =
        function.instructions[key.instruction_index];
    const auto &operation = instruction.semantics.operation;
    const auto issue = [&](std::string code, std::string message) {
      issues.insert({std::move(code), std::move(message), atom.site});
    };
    if (operation != "alloc" && !FullWarp(atom)) {
      // As for tcgen05.alloc (AllocationRecords): a missing lane of a full warp is undefined behavior.
      if (WarpIsFull(facts, atom.site.warp))
        issue("tmem_lifetime_lanes_missing",
              "tcgen05." + operation + " is not executed by every thread of its full warp (missing lanes " +
                  MissingLanes(atom) + "; undefined behavior)");
      else
        issue("tmem_noncollective_lifetime",
              "tcgen05." + operation +
                  " must be executed by all 32 threads of its warp");
    }
    if (operation != "dealloc" || !FullWarp(atom))
      continue;
    const auto group = CtaGroup(instruction);
    if (group != 1 && !(options.allow_cta_group2 && group == 2)) {
      issue("tmem_cta_group_2",
            "cta_group::2 TMEM lifetime operation spans two CTAs");
      continue;
    }
    if (instruction.operands.size() != 2) {
      issue("tmem_malformed_dealloc",
            "tcgen05.dealloc must provide taddr and nCols");
      continue;
    }
    std::set<TmemPointer> pointers;
    bool unresolved = false;
    std::optional<Integer> constant;
    for (const auto &[lane, execution] : atom.lanes) {
      const auto value = provenance.Resolve(atom.site.warp, execution, std::size_t{0}, lane);
      auto pointer = provenance.NormalizeTaddr(value);
      if (pointer)
        pointers.insert(*pointer);
      else {
        unresolved = true;
        if (const auto *integer = std::get_if<Integer>(&value); integer && ConstantUnallocated(provenance))
          constant = *integer;
      }
    }
    if (constant) {
      issue("tmem_constant_address_unallocated", ConstantUnallocatedMessage("dealloc", *constant, provenance));
      continue;
    }
    if (unresolved) {
      issue("tmem_unresolved_dealloc_pointer",
            "deallocation taddr has no lane-uniform allocation provenance");
      continue;
    }
    if (pointers.size() != 1) {
      issue("tmem_nonuniform_dealloc_pointer",
            "deallocation lanes select different allocation pointers");
      continue;
    }
    const auto &pointer = *pointers.begin();
    const auto *allocation = provenance.AllocationById(pointer.allocation);
    if (!allocation) {
      issue("tmem_unknown_deallocation",
            "deallocation refers to an unknown allocation identity");
      continue;
    }
    if (pointer.encoded_offset) {
      issue("tmem_dealloc_nonbase",
            "deallocation taddr is not the allocation base");
      continue;
    }
    std::set<Integer> columns;
    for (const auto &[lane, execution] : atom.lanes) {
      const auto value =
          provenance.Resolve(atom.site.warp, execution, std::size_t{1}, lane);
      if (const auto *integer = std::get_if<Integer>(&value))
        columns.insert(*integer);
      else
        unresolved = true;
    }
    if (unresolved) {
      issue("tmem_unresolved_dealloc_size",
            "deallocation nCols is not statically known in every lane");
      continue;
    }
    if (columns.size() != 1) {
      // PTX ISA: "undefined if all the threads in the warp do not use the same values of nCols".
      issue("tmem_nonuniform_dealloc_size",
            "deallocation lanes use different nCols values (undefined behavior)");
      continue;
    }
    if (*columns.begin() != allocation->columns) {
      issue("tmem_dealloc_size_mismatch",
            "deallocation nCols=" + columns.begin()->str() +
                " does not match allocation nCols=" +
                std::to_string(allocation->columns));
      continue;
    }
    deallocation_by_site[key] = pointer.allocation;
    dealloc_by_allocation[pointer.allocation].insert(atom.site);
    deallocations.emplace(atom.site, pointer.allocation);
  }
  const auto visited = InstructionFlags(function, [](const Instruction &instruction) {
    return instruction.semantics.category == "tmem_lifetime" || TmemAsync(instruction);
  });
  std::size_t count = 0;
  for (std::size_t index = 0; index < facts.LaneCount(); ++index) {
    const auto lane = facts.Lane(index);
    const auto warp = facts.Warp(lane), lane_id = facts.LaneId(lane);
    std::set<TmemAllocationId> freed;
    LaneRecords records(facts, lane, site);
    for (std::size_t pos = 0; pos < records.size(); ++pos) {
      Poll(options, count);
      const auto execution = records.Meta(pos);
      if (!visited[execution.instruction_id()])
        continue;
      const auto &instruction =
          function.instructions[execution.instruction_id()];
      const auto &semantics = instruction.semantics;
      if (semantics.category == "tmem_lifetime") {
        if (semantics.operation != "dealloc") {
          const auto group = CtaGroup(instruction);
          if (group != 1 && !(options.allow_cta_group2 && group == 2))
            issues.insert(
                {"tmem_cta_group_2",
                 "cta_group::2 TMEM lifetime operation spans two CTAs",
                 Site(facts, warp, execution)});
        } else {
          const auto found = deallocation_by_site.find(
              {warp, instruction.id, execution.occurrence()});
          if (found != deallocation_by_site.end())
            freed.insert(found->second);
        }
        continue;
      }
      if (instruction.opcode != "tcgen05" || semantics.category != "async")
        continue;
      const auto site = Site(facts, warp, execution);
      if (CtaGroup(instruction) == 2 && !options.allow_cta_group2) {
        issues.insert({"tmem_cta_group_2",
                       "cta_group::2 tcgen05 access spans two CTAs", site});
        continue;
      }
      for (const auto operand : TmemOperands(facts, instruction)) {
        const auto value = provenance.Resolve(warp, records.Operand(pos, operand), operand, lane_id);
        const auto pointer = provenance.NormalizeTaddr(value);
        if (!pointer) {
          if (const auto *integer = std::get_if<Integer>(&value); integer && ConstantUnallocated(provenance)) {
            issues.insert({"tmem_constant_address_unallocated",
                           ConstantUnallocatedMessage(semantics.operation, *integer, provenance), site});
            continue;
          }
          issues.insert({"tmem_unresolved_use_pointer",
                         "tcgen05." + semantics.operation +
                             " taddr has no unique allocation provenance",
                         site});
          continue;
        }
        uses.insert({site, pointer->allocation, pointer->encoded_offset,
                     semantics.operation});
        if (freed.contains(pointer->allocation))
          issues.insert({"tmem_use_after_free",
                         "tcgen05." + semantics.operation + " uses " +
                             pointer->ResourceName() +
                             " after its deallocation",
                         site});
      }
    }
  }
  for (const auto &allocation : provenance.allocations) {
    const auto found = dealloc_by_allocation.find(allocation.identifier);
    if (found == dealloc_by_allocation.end() || found->second.empty())
      issues.insert(
          {"tmem_missing_dealloc",
           allocation.identifier.ResourceName() + " is never deallocated",
           allocation.site});
    else if (found->second.size() > 1)
      issues.insert({"tmem_multiple_dealloc",
                     allocation.identifier.ResourceName() + " has " +
                         std::to_string(found->second.size()) +
                         " distinct deallocation occurrences",
                     *found->second.begin()});
  }
  const auto retirement = RetirementSites(facts, site, options);
  std::set<TmemAllocationId> relevant;
  for (const auto &[key, _] : atoms)
    relevant.insert(key);
  for (const auto &publication : provenance.publication_reads)
    relevant.insert(publication.site.Key());
  for (const auto &use : uses)
    relevant.insert(use.site.Key());
  for (const auto &[_, wait] : retirement)
    relevant.insert(wait.Key());
  const auto positions = RelevantPositions(facts, relevant, options);
  const auto before = [&](const TmemAtomSite &source,
                          const TmemAtomSite &target) {
    return Precedes(positions, source, target);
  };
  for (std::size_t i = 0; i < provenance.allocations.size(); ++i) {
    const auto &left = provenance.allocations[i];
    for (std::size_t j = i + 1; j < provenance.allocations.size(); ++j) {
      const auto &right = provenance.allocations[j];
      if (left.columns == right.columns)
        continue;
      const auto &larger = left.columns > right.columns ? left : right;
      const auto &smaller = left.columns > right.columns ? right : left;
      if (before(larger.site, smaller.site))
        continue;
      if (before(smaller.site, larger.site))
        // PTX ISA: "Increasing the number of columns between two allocations results in
        // undefined behavior."
        issues.insert({"tmem_increasing_alloc_size",
                       "allocation nCols increases from " +
                           std::to_string(smaller.columns) + " to " +
                           std::to_string(larger.columns) + " (undefined behavior)",
                       larger.site});
      else
        obligations.insert({"larger_allocation_before_smaller",
                            larger.identifier, larger.site, smaller.site,
                            "the " + std::to_string(larger.columns) +
                                "-column allocation must happen before the " +
                                std::to_string(smaller.columns) +
                                "-column allocation so nCols never increases"});
    }
  }
  for (const auto &allocation : provenance.allocations) {
    for (const auto &[key, atom] : atoms) {
      if (function.instructions[key.instruction_index]
              .semantics.operation != "relinquish_alloc_permit")
        continue;
      if (before(allocation.site, atom.site))
        continue;
      if (before(atom.site, allocation.site))
        // PTX ISA tcgen05.relinquish_alloc_permit: "it is illegal for a CTA to perform
        // tcgen05.alloc after any of its constituent threads execute
        // tcgen05.relinquish_alloc_permit" (a PTX violation, reported as undefined behavior).
        issues.insert({"tmem_alloc_after_relinquish",
                       "tcgen05.alloc executes after allocation permission was "
                       "relinquished (PTX ISA: illegal)",
                       allocation.site});
      else
        obligations.insert({"allocation_before_relinquish",
                            allocation.identifier, allocation.site, atom.site,
                            "allocation must happen before the cross-warp "
                            "relinquish_alloc_permit occurrence"});
    }
  }
  for (const auto &publication : provenance.publication_reads) {
    const auto &allocation = *provenance.AllocationById(publication.allocation);
    if (!before(allocation.site, publication.site))
      obligations.insert({"alloc_publication_before_load",
                          publication.allocation, allocation.site,
                          publication.site,
                          "the allocation's 4-byte shared taddr write must "
                          "happen before the consumer shared load"});
  }
  for (const auto &use : uses) {
    const auto *allocation = provenance.AllocationById(use.allocation);
    if (!allocation)
      throw std::logic_error("TMEM provenance refers to missing allocation");
    if (!before(allocation->site, use.site))
      obligations.insert({"allocation_before_use", use.allocation,
                          allocation->site, use.site,
                          use.allocation.ResourceName() +
                              " must be allocated before tcgen05." +
                              use.operation + " uses it"});
  }
  for (const auto &[site, id] : deallocations) {
    const auto &allocation = *provenance.AllocationById(id);
    if (before(allocation.site, site))
      continue;
    if (before(site, allocation.site))
      issues.insert({"tmem_dealloc_before_alloc",
                     "tcgen05.dealloc executes before its allocation", site});
    else
      obligations.insert(
          {"allocation_before_dealloc", id, allocation.site, site,
           "allocation must happen before its cross-warp deallocation"});
  }
  for (const auto &use : uses) {
    const auto sites = dealloc_by_allocation.find(use.allocation);
    if (sites == dealloc_by_allocation.end())
      continue;
    for (const auto &site : sites->second) {
      const auto wait = retirement.find(use.site);
      if (wait != retirement.end() && before(wait->second, site))
        continue;
      obligations.insert(
          {"access_completion_before_dealloc", use.allocation, use.site, site,
           "tcgen05." + use.operation +
               " must complete before the allocation is deallocated"});
    }
  }
  result.uses.assign(uses.begin(), uses.end());
  result.deallocations.assign(deallocations.begin(), deallocations.end());
  result.issues.assign(issues.begin(), issues.end());
  result.ordering_obligations.assign(obligations.begin(), obligations.end());
  result.cluster_pairing_required = std::any_of(
      provenance.allocations.begin(), provenance.allocations.end(),
      [](const auto &allocation) { return allocation.cta_group == 2; });
  // Whether every two allocations of this CTA are live at the same time, so that the allocator
  // gave them disjoint columns (TmemLifetimeAnalysis::allocations_coexist). For A != B with
  // deallocations dA, dB (none: live until the CTA exits): alloc(A) precedes dB and alloc(B)
  // precedes dA in one thread's program order (`before`, same warp), so both are allocated at
  // max(alloc(A), alloc(B)) < min(dA, dB). Only cta_group::1 allocations (cta_group::2 ones also
  // place columns in the peer CTA), at most 512 columns in all, no blocking issue, at most 64
  // allocations (else not decided). O(allocations^2 * lanes).
  {
    const auto &allocations = provenance.allocations;
    bool coexist = !allocations.empty() && allocations.size() <= 64 && result.issues.empty();
    std::uint64_t columns = 0;
    for (const auto &allocation : allocations) {
      columns += allocation.columns;
      if (allocation.cta_group != 1) coexist = false;
    }
    if (columns > 512) coexist = false;
    const auto precedes_deallocation = [&](const TmemAllocation &allocated, const TmemAllocation &freed) {
      const auto found = dealloc_by_allocation.find(freed.identifier);
      if (found == dealloc_by_allocation.end()) return true;
      for (const auto &site : found->second)
        if (!before(allocated.site, site)) return false;
      return true;
    };
    for (std::size_t i = 0; coexist && i < allocations.size(); ++i)
      for (std::size_t j = i + 1; coexist && j < allocations.size(); ++j)
        coexist = precedes_deallocation(allocations[i], allocations[j]) &&
                  precedes_deallocation(allocations[j], allocations[i]);
    result.allocations_coexist = coexist;
  }
  return result;
}
} // namespace sentryward::frontend::ptx
