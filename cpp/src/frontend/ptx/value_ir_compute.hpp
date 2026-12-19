#pragma once
#include "value_ir_impl.hpp"

namespace sentryward::frontend::ptx {
namespace {
void ValueTemplateExtractor::InstructionValue() {
  const auto &i = *instruction_;
  if (i.opcode == "cp" && Has(i, "reduce") && Has(i, "bulk") && !Has(i, "tensor")) { BulkReduce(); return; }
  // cp.reduce.async.bulk.tensor: a TMA tensor reduction (value_ir_tma.hpp, ResolvedTma).
  if (i.opcode == "cp" && Has(i, "reduce") && Has(i, "bulk") && Has(i, "tensor")) { Tma(); return; }
  if (i.semantics.atomic_add && !In(i.opcode, {"atom", "red"})) {
    Fail("atomic_add_value_semantics_unsupported", "Atomic add numerical semantics are unsupported");
    Invalidate(); return;
  }
  if (record_->normalized_clc_result().has_value()) {
    for (const auto& destination : i.destinations)
      Bind(destination, Constant(Pred(), *record_->normalized_clc_result() ? "true" : "false"));
    return;
  }
  if (i.opcode == "setmaxnreg") return;
  // activemask.b32 d: the executor gives d its value (all 32 lanes, under its converged full-warp
  // model) where it is known, and every reader of d that needs it statically (a shuffle, vote or
  // redux membermask, Known) reads that executed value at its own record. d has no value node here:
  // it is invalidated, so a data use of it is refused (missing definition), never guessed.
  if (i.opcode == "activemask") { Invalidate(); return; }
  if (i.opcode == "clusterlaunchcontrol" && i.semantics.operation == "try_cancel_complete_tx") {
    if (facts_.launch().ClusterLaunchCancellation()) {
      Fail("cluster_launch_control_outcome", "CLC numerical response needs the no-cancellation scenario"); return;
    }
    if (i.operands.size() != 2) throw std::invalid_argument("CLC response requires destination and barrier");
    auto address = Address(Trim(module_.view(i.operands[0])));
    if (!address) return;
    const auto response = Add(std::make_unique<v::FailedClcResponseOp>(), {}, origin_).result();
    const auto shape = frame_.cluster_dim();
    const auto count = Has(i,"multicast::cluster::all") ? shape[0]*shape[1]*shape[2] : 1u;
    for (unsigned rank = 0; rank < count; ++rank) {
      auto destination = address->value;
      if (Has(i,"multicast::cluster::all")) {
        const auto target = Constant(U32(), std::to_string(rank));
        destination = Add(std::make_unique<v::PtxScalarOp>(v::PtxScalarOpcode::ClusterSharedAddress,
            address->type.value, std::vector{address->type.value}), {destination, target.value}, origin_).result();
      }
      Add(std::make_unique<v::StoreOp>(), {destination, response}, origin_);
    }
    return;
  }
  if (i.opcode == "mapa") {
    if (i.operands.size() != 3 || !Has(i, "shared::cluster") || !(Has(i, "u32") || Has(i, "u64"))) {
      Fail("unsupported_mapa", "Expected mapa.shared::cluster.u32/u64"); Invalidate(); return;
    }
    const auto type = Has(i, "u64") ? U64() : U32();
    auto base = Operand(std::string(module_.view(i.operands[1])), type);
    auto rank = Operand(std::string(module_.view(i.operands[2])), U32());
    if (base) base = Reinterpret(*base, type);
    if (rank) rank = Reinterpret(*rank, U32());
    if (!base || !rank) { Invalidate(); return; }
    const auto value = Add(std::make_unique<v::PtxScalarOp>(v::PtxScalarOpcode::ClusterSharedAddress,
        type.value, std::vector{type.value}), {base->value, rank->value}, origin_).result();
    Bind(std::string(module_.view(i.operands[0])), {value, type});
    return;
  }
  if (i.control != "none") {
    if (i.control == "call") {
      Fail("unsupported_call", "Opaque calls do not provide value definitions"); Invalidate();
    }
    return;
  }
  if (In(i.opcode, {"prefetch", "prefetchu"})) {
    std::string modifiers;
    for (const auto& modifier : i.modifiers) {
      if (!modifiers.empty()) modifiers += '.';
      modifiers += modifier;
    }
    const bool valid = i.opcode == "prefetchu" ? modifiers == "L1" :
        In(modifiers, {"L1", "L2", "global.L1", "global.L2", "local.L1", "local.L2",
                       "global.L2::evict_last", "global.L2::evict_normal",
                       "L1::32B.valid_addr", "global.L1::32B.valid_addr",
                       "tensormap", "const.tensormap", "param.tensormap"});
    if (!valid || i.operands.size() != 1) {
      Fail("unsupported_prefetch", "Unsupported cache-prefetch form"); return;
    }
    const auto address = Trim(module_.view(i.operands[0]));
    if (!address.starts_with('[') || !address.ends_with(']')) {
      Fail("unsupported_prefetch", "Cache prefetch requires a bracketed address"); return;
    }
    return;
  }
  if (i.opcode == "tcgen05") { Tcgen(); return; }
  if (i.opcode == "cp" && Has(i,"reduce")) {
    Fail("atomic_reduction_value_not_modeled", "Atomic bulk reduction needs a read-modify-write value effect and reduction-aware memory elimination");
    Invalidate(); return;
  }
  if (i.opcode == "cp" && Has(i, "async") && Has(i, "bulk") && Has(i, "tensor") && !Has(i, "prefetch")) { Tma(); return; }
  if (i.semantics.category == "memory" && In(i.opcode, {"ld", "ldu", "st"}) && !i.semantics.asynchronous) {
    Memory(); return;
  }
  // st.async.shared::cluster.mbarrier::complete_tx::bytes [a], b, [mbar]: the store of b at the
  // (peer) shared::cluster address a; the barrier operand only signals its completion, which the
  // synchronization check orders before the consumer's reads (the memory link joins the value
  // Store to the instruction's write effect, as for st.shared::cluster).
  if (i.opcode == "st" && i.semantics.operation == "st_async_complete_tx") { Memory(); return; }
  if (i.opcode == "cp" && i.semantics.operation == "copy") { AsyncCopy(); return; }
  if (i.opcode == "cp" && In(i.semantics.operation, {"bulk_complete_tx", "bulk_copy"})) { BulkCopy(); return; }
  if (i.opcode == "tensormap") { TensorMap(); return; }
  if (i.opcode == "mbarrier" && i.semantics.operation == "inval") { MbarrierInvalidate(); return; }
  // Rule (order-free atomic as a reduction Store): `atom{.sem}{.scope}.space.op.T d, [a], b` and
  // `red{.sem}{.scope}.space.op.T [a], b`, space .shared / .shared::cta / .global, with
  // - op max / min on u32, s32, u64, s64;
  // - op and / or / xor on b32, b64 (read as u32 / u64: the bitwise operations ignore signedness);
  // - op add on u32, s32, u64 (modulo 2^w) or on f32, f64, f16, bf16 (.noftz for the halves);
  // - a float extremum emulation site (atomic_patterns.h): op max / min on the site's float type,
  //   the payload register read as that float (the same bits).
  // The element at a becomes op(old, b), one reduction Store (MemoryAttributes::reduction, as
  // cp.reduce.async.bulk's). The integer operations are exact, commutative and associative (add
  // modulo 2^w), so the element's final contents do not depend on the order of the combinations;
  // the float extremum is exact as well (atomic_patterns.h). A floating add rounds each step, so
  // its final bits depend on the order; the comparison reads it as the ideal-real sum of the prior
  // contents and every contribution (order_independent_atomics), as it
  // reads MMA and reduction reorderings. The synchronization stage admitted these atomics (exactly
  // commutative, or under order_independent_atomics) or refused the launch. atom's result, the old
  // value, does depend on that order: it is one OpaqueValue, so a projection that reaches it is
  // refused (unspecified_value_dependence), never given a value; an unread result is never
  // projected. Memory elimination combines the contributions per element (ReducedContents) and
  // reads whole reduced elements (ReducedRead) where the synchronization stage ordered the read
  // after every combination. Packed halves (.f16x2, .bf16x2), vectors, cas / exch / inc / dec, and
  // other spaces keep the refusal below. Cost: one Store (and one OpaqueValue for atom) per template.
  if (In(i.opcode, {"atom", "red"}) && i.semantics.category == "memory" && !i.semantics.asynchronous) {
    const bool atom = i.opcode == "atom";
    std::optional<std::string> operation, element;
    bool space = false, valid = true, noftz = false;
    for (const auto& modifier : i.modifiers) {
      if (In(modifier, {"relaxed", "acquire", "release", "acq_rel", "cta", "cluster", "gpu", "sys"})) continue;
      if (In(modifier, {"shared", "shared::cta", "global"}) && !space) { space = true; continue; }
      if (modifier == "noftz" && !noftz) { noftz = true; continue; }
      if (!operation && In(modifier, {"add", "min", "max", "and", "or", "xor"})) { operation = modifier; continue; }
      if (!element && In(modifier, {"u32", "s32", "u64", "s64", "b32", "b64", "f32", "f64", "f16", "bf16"})) {
        element = modifier; continue;
      }
      valid = false;
    }
    if (valid && operation && element) {
      const bool bitwise = In(*operation, {"and", "or", "xor"});
      const bool floating = In(*element, {"f32", "f64", "f16", "bf16"});
      if (bitwise != element->starts_with('b')) valid = false;
      if (floating && *operation != "add") valid = false;
      if (*operation == "add" && *element == "s64") valid = false;
      if (noftz != (*operation == "add" && In(*element, {"f16", "bf16"}))) valid = false;
    }
    // The payload's type as the instruction spells it, and the reduction's element type.
    std::string payload_spelling = element.value_or(""), reduction_spelling = payload_spelling;
    if (valid && element && element->starts_with('b')) reduction_spelling = payload_spelling = "u" + element->substr(1);
    if (const auto site = i.id < float_extremum_sites_.size() ? float_extremum_sites_[i.id] : FloatExtremumSite::kNone;
        valid && site != FloatExtremumSite::kNone) {
      const bool wide = site == FloatExtremumSite::kMax64 || site == FloatExtremumSite::kMin64;
      operation = site == FloatExtremumSite::kMax32 || site == FloatExtremumSite::kMax64 ? "max" : "min";
      reduction_spelling = wide ? "f64" : "f32";
    }
    if (valid && space && operation && element && i.operands.size() == (atom ? 3u : 2u)) {
      const auto payload_type = PtxType(payload_spelling), type = PtxType(reduction_spelling);
      auto address = Address(std::string(module_.view(i.operands[atom ? 1 : 0])));
      if (!type || !payload_type || !address) { Invalidate(); return; }
      auto payload = Operand(std::string(Trim(module_.view(i.operands[atom ? 2 : 1]))), *payload_type);
      if (payload) payload = Reinterpret(*payload, *type);
      if (!payload) { Invalidate(); return; }
      v::MemoryAttributes attributes;
      attributes.reduction = v::MemoryAttributes::Reduction{*operation, type->value.element()};
      Add(std::make_unique<v::StoreOp>(std::move(attributes)), {address->value, payload->value}, origin_);
      if (atom) {
        const auto result_type = PtxType(payload_spelling);
        std::string provenance = "atom result (the element's old value depends on the order of the atomics)";
        if (origin_.instruction_index) provenance += " at instruction " + std::to_string(*origin_.instruction_index);
        Bind(std::string(Trim(module_.view(i.operands[0]))),
             Expression{Add(std::make_unique<v::OpaqueValueOp>(result_type->value, provenance), {}, origin_).result(),
                        *result_type});
      }
      return;
    }
  }
  if (i.semantics.atomic_add) {
    Fail("atomic_add_value_semantics_unsupported", "Atomic add numerical semantics are unsupported");
    Invalidate(); return;
  }
  if (i.semantics.category == "compute") { Compute(); return; }
  if (i.semantics.memory_effect || !i.destinations.empty() || !i.semantics.modeled) {
    Fail("unsupported_operation", "No value-IR model for '" + i.opcode + "' (including its memory effects/results)");
    Invalidate();
  }
  // Synchronization-only events have no scalar value semantics. Their identity
  // remains in the execution records, and memory-node origins support a future join.
}

void ValueTemplateExtractor::Compute() {
  const auto &i = *instruction_;
  if (i.opcode == "elect") {
    if (i.modifiers != std::vector<std::string>{"sync"} || i.operands.size() != 2) {
      Fail("unsupported_election", "elect.sync requires lane/predicate destinations and a membermask"); Invalidate(); return;
    }
    const auto destinations = Split(module_.view(i.operands[0]), '|');
    if (destinations.size() != 2 || destinations[0].empty() || destinations[1].empty() || destinations[1] == "_") {
      Fail("unsupported_election", "elect.sync requires d|p destinations"); Invalidate(); return;
    }
    const auto raw = Known(std::string(module_.view(i.operands[1])));
    if (!raw || *raw < -(Integer(1) << 31) || *raw > UINT32_MAX) {
      Fail("unsupported_election", "Election membermask is invalid or not statically determined"); Invalidate(); return;
    }
    const auto mask = (*raw & 0xffffffff).convert_to<std::uint32_t>();
    if (facts_.LaneId(lane_) >= 32 || !mask || !(mask & (1u << facts_.LaneId(lane_)))) {
      Fail("unsupported_election", "Election issuer is outside membermask"); Invalidate(); return;
    }
    auto chosen = facts_.launch().elect_lane();
    if (!chosen) {
      if (std::popcount(mask) != 1) {
        Fail("unsupported_election", "Election policy is not configured"); Invalidate(); return;
      }
      chosen = std::countr_zero(mask);
    } else if (*chosen >= 32 || !(mask & (1u << *chosen))) {
      chosen = std::countr_zero(mask);
    }
    if (destinations[0] != "_") Bind(destinations[0], Constant(U32(), std::to_string(*chosen)));
    Bind(destinations[1], Constant(Pred(), facts_.LaneId(lane_) == *chosen ? "true" : "false"));
    return;
  }
  if (i.opcode == "isspacep") {
    // The answer follows from the address's provenance, as the executor decided it.
    const auto *address = i.operands.size() == 2 && i.modifiers.size() == 1
        ? facts_.Value(*record_, Trim(module_.view(i.operands[1]))) : nullptr;
    const auto inside = address ? GenericAddressInSpace(i.modifiers[0], *address, facts_.launch().resources()) : std::nullopt;
    if (!inside) { Fail("unsupported_isspacep", "isspacep needs an address of known state space"); Invalidate(); return; }
    Bind(Trim(module_.view(i.operands[0])), Constant(Pred(), *inside ? "true" : "false"));
    return;
  }
  if (i.opcode == "dp4a") { Dp4a(); return; }
  if (i.opcode == "cvt" && Has(i, "pack")) {
    // cvt.pack.sat (PTX ISA, Data Movement and Conversion Instructions: cvt.pack):
    //   cvt.pack.sat.convertType.abType d, a, b;          .convertType = {.u16, .s16}, .abType = .s32
    //   cvt.pack.sat.convertType.abType.cType d, a, b, c; .convertType = {.u2, .s2, .u4, .s4, .u8, .s8},
    //                                                     .abType = .s32, .cType = .b32
    // "ta = clamp(a, MIN(convertType), MAX(convertType)); tb likewise; td = tb; td[size, 2 size) = ta;
    // d = td for .u16/.s16, else d[0, 2 size) = td[0, 2 size) and d[2 size, 32) = c[0, 32 - 2 size)".
    // Lowered for the 8- and 16-bit convert types as d = {sat(b), sat(a)[, c's low 16 bits]}, lowest
    // bits first, with sat(x) = max(min(x, MAX), MIN) in s32 and its low `size` bits (the two's-
    // complement or unsigned encoding of the clamped value, which lies in the convert type's range).
    // Exact: an integer clamp and a bit placement; the sub-byte convert types are refused. O(1) nodes.
    std::vector<std::string> types;
    bool sat = false, pack = false;
    for (const auto &m : i.modifiers) {
      if (m == "pack" && !pack) pack = true;
      else if (m == "sat" && !sat) sat = true;
      else types.push_back(m);
    }
    const bool halves = types.size() == 2 && In(types[0], {"u16", "s16"}) && types[1] == "s32" && i.operands.size() == 3;
    const bool bytes = types.size() == 3 && In(types[0], {"u8", "s8"}) && types[1] == "s32" && types[2] == "b32" &&
                       i.operands.size() == 4;
    if (!sat || !(halves || bytes)) {
      Fail("unsupported_operation", "Only cvt.pack.sat.{u16,s16}.s32 and cvt.pack.sat.{u8,s8}.s32.b32 have an exact value model");
      Invalidate(); return;
    }
    const auto s32 = *PtxType("s32");
    const auto lane = *PtxType(types[0]);
    const bool sign = types[0].front() == 's';
    const Integer high = sign ? (Integer(1) << (lane.bits - 1)) - 1 : (Integer(1) << lane.bits) - 1;
    const Integer low = sign ? -(Integer(1) << (lane.bits - 1)) : Integer(0);
    const auto text = [&](unsigned n) { return std::string(Trim(module_.view(i.operands[n]))); };
    const auto clamp = [&](unsigned n) -> std::optional<Expression> {
      auto source = Operand(text(n), s32);
      if (source) source = Reinterpret(*source, s32);
      if (!source) return std::nullopt;
      const auto binary = [&](v::BinaryOpcode opcode, const Expression &x, const Integer &bound) {
        return Expression{Add(std::make_unique<v::BinaryOp>(opcode, s32.value),
                              {x.value, Constant(s32, bound.convert_to<std::string>()).value}, origin_).result(), s32};
      };
      return Part(binary(v::BinaryOpcode::Maximum, binary(v::BinaryOpcode::Minimum, *source, high), low), lane, 0);
    };
    Expression packed{{}, *PtxType("b32")};
    for (const unsigned n : {2u, 1u}) {
      auto part = clamp(n);
      if (!part) { Invalidate(); return; }
      packed.components.push_back(*part);
    }
    if (bytes) {
      auto c = Operand(text(3), *PtxType("b32"));
      if (c) c = Reinterpret(*c, *PtxType("b32"));
      if (c) c = Part(*c, *PtxType("b16"), 0);
      if (!c) { Invalidate(); return; }
      packed.components.push_back(*c);
    }
    Bind(text(0), packed);
    return;
  }
  if (i.opcode == "mul" && std::any_of(i.modifiers.begin(), i.modifiers.end(), [](const std::string& m) {
        return m.size() > 2 && m.ends_with("x4") && (m.starts_with('e') || m.starts_with("ue")); })) {
    AlternateMul(); return;
  }
  static const std::map<std::string, std::pair<unsigned, unsigned>> arities{
      {"mov", {1, 1}}, {"cvt", {1, 2}}, {"cvta", {1, 1}},
      {"abs", {1, 1}}, {"neg", {1, 1}}, {"not", {1, 1}}, {"cnot", {1, 1}},
      {"clz", {1, 1}}, {"popc", {1, 1}}, {"brev", {1, 1}}, {"bfind", {1, 1}},
      {"sin", {1, 1}}, {"cos", {1, 1}}, {"lg2", {1, 1}}, {"ex2", {1, 1}},
      {"rcp", {1, 1}}, {"sqrt", {1, 1}}, {"rsqrt", {1, 1}}, {"tanh", {1, 1}}, {"testp", {1, 1}},
      {"add", {2, 2}}, {"addc", {2, 2}}, {"sub", {2, 2}}, {"subc", {2, 2}},
      {"mul", {2, 2}}, {"div", {2, 2}}, {"rem", {2, 2}}, {"min", {2, 3}}, {"max", {2, 3}},
      {"and", {2, 2}}, {"or", {2, 2}}, {"xor", {2, 2}}, {"shl", {2, 2}}, {"shr", {2, 2}},
      {"copysign", {2, 2}}, {"setp", {2, 3}}, {"set", {2, 3}},
      {"mad", {3, 3}}, {"madc", {3, 3}}, {"fma", {3, 3}}, {"selp", {3, 3}}, {"slct", {3, 3}},
      {"bfe", {3, 3}}, {"prmt", {3, 3}}, {"bfi", {4, 4}}, {"lop3", {4, 5}}, {"shf", {3, 3}}};
  auto arity = arities.find(i.opcode);
  if (arity == arities.end()) {
    Fail("unsupported_operation", "No exact per-thread value model for compute operation '" + i.opcode + "'"); Invalidate(); return;
  }
  if (i.operands.empty() || i.operands.size() - 1 < arity->second.first || i.operands.size() - 1 > arity->second.second) {
    Fail("unsupported_operands", "Unsupported operand count for '" + i.opcode + "'"); Invalidate(); return;
  }
  std::vector<Type> types;
  static const std::set<std::string> modifiers{
      "rn", "rz", "rm", "rp", "rna", "rni", "rzi", "rmi", "rpi", "approx", "full", "ftz", "sat", "satfinite", "relu",
      "lo", "hi", "wide", "cc", "to", "global", "shared", "local", "const", "param", "shared::cta", "shared::cluster",
      "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hs", "equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan",
      "and", "or", "xor", "shiftamt", "f4e", "b4e", "rc8", "ecl", "ecr", "rc16", "l", "r", "wrap", "clamp",
      "finite", "infinite", "number", "notanumber", "normal", "subnormal", "NaN", "abs", "oob", "xorsign"};
  for (const auto &modifier : i.modifiers) {
    if (auto type = PtxType(modifier)) types.push_back(*type);
    else if (!modifiers.contains(modifier)) {
      Fail("unsupported_modifier", "Unsupported modifier '" + modifier + "' on '" + i.opcode + "'"); Invalidate(); return;
    }
  }
  if (types.empty()) { Fail("missing_type", "No supported PTX type for '" + i.opcode + "'"); Invalidate(); return; }
  auto result_type = types.front();
  auto source_type = (In(i.opcode, {"cvt", "set", "slct"}) && types.size() > 1) ? types.back() : types.front();
  if (In(i.opcode, {"setp", "testp"})) result_type = Pred();
  if (In(i.opcode, {"clz", "popc", "bfind"})) result_type = U32();
  if (Has(i, "wide")) {
    auto wide = PtxType(std::string(1, source_type.spelling.front()) + std::to_string(source_type.bits * 2));
    if (!wide) { Fail("unsupported_type", "Unsupported wide result type"); Invalidate(); return; }
    result_type = *wide;
  }
  // Scalar mixed add/sub widen only a; c and d already have f32 type.
  // https://docs.nvidia.com/cuda/parallel-thread-execution/#mixed-precision-floating-point-instructions-add
  const bool mixed_add_sub = In(i.opcode, {"add", "sub"}) && types.size() == 2 &&
      types[0].spelling == "f32" && In(types[1].spelling, {"f16", "bf16"});
  auto destination_text = Trim(module_.view(i.operands.front()));
  const bool destination_vector = destination_text.starts_with('{') && destination_text.ends_with('}');
  if (destination_vector) destination_text = destination_text.substr(1, destination_text.size() - 2);
  auto destinations = Split(destination_text, destination_vector ? ',' : '|');
  if (i.opcode == "selp") {
    if (auto predicate = Known(std::string(module_.view(i.operands[3])), cohort_template)) {
      auto value = Operand(std::string(module_.view(i.operands[*predicate != 0 ? 1 : 2])), result_type);
      if (value) value = Reinterpret(*value, result_type);
      if (value) Bind(destinations.front(), *value); else Invalidate();
      return;
    }
  }
  std::vector<Type> result_types;
  for (const auto &destination : destinations) {
    auto type = result_type;
    if (destination_vector) {
      auto declared = declarations_.find(Resolve(destination, i.scope));
      if (i.opcode == "mov" && destination == "_" &&
          (destinations.size() == 2 || destinations.size() == 4) &&
          result_type.bits % destinations.size() == 0) {
        const auto width = result_type.bits / destinations.size();
        result_types.push_back(*PtxType("b" + std::to_string(width)));
        continue;
      }
      if (i.opcode != "mov" || declared == declarations_.end()) {
        Fail("unsupported_vector_compute", "Only explicit mov register packing/unpacking is supported"); Invalidate(); return;
      }
      type = declared->second;
    } else if (destinations.size() > 1 && i.opcode != "setp") {
      Fail("unsupported_multi_result", "Unsupported multi-destination compute operation"); Invalidate(); return;
    }
    result_types.push_back(type);
  }
  std::vector<Expression> operands;
  std::vector<std::string> labels;
  bool valid = true;
  for (std::size_t n = 1; n < i.operands.size(); ++n) {
    auto text = Trim(module_.view(i.operands[n]));
    auto type = source_type;
    if (i.opcode == "fma" && types.size() == 2 && n <= 2) type = types[1];
    if (mixed_add_sub && n == 1) type = types[1];
    if ((i.opcode == "selp" && n == 3) || (In(i.opcode, {"setp", "set"}) && n == 3)) type = Pred();
    if ((In(i.opcode, {"shl", "shr"}) && n == 2) || (i.opcode == "bfe" && n >= 2) ||
        (i.opcode == "bfi" && n >= 3) || (i.opcode == "lop3" && n == 4)) type = U32();
    if (i.opcode == "mad" && Has(i, "wide") && n == 3) type = result_type;
    if (i.opcode == "slct" && n < 3) type = result_type;
    if (text.starts_with('{') && text.ends_with('}')) {
      if (i.opcode != "mov") { Fail("unsupported_vector_compute", "Non-mov register packs require explicit layout support"); valid = false; continue; }
      const auto parts = Split(std::string_view(text).substr(1, text.size() - 2), ',');
      if ((parts.size() != 2 && parts.size() != 4) || type.bits % parts.size() != 0) {
        Fail("invalid_register_pack", "mov pack needs two or four equal-width components"); Invalidate(); return;
      }
      const auto component_type = PtxType("b" + std::to_string(type.bits / parts.size()));
      if (!component_type) { Fail("invalid_register_pack", "Unsupported mov component width"); Invalidate(); return; }
      for (const auto &part : parts) {
        const auto declared = declarations_.find(Resolve(part, i.scope));
        auto expression = Operand(part, declared == declarations_.end() ? *component_type : declared->second, true);
        if (expression) { operands.push_back(*expression); labels.push_back(part); } else valid = false;
      }
    } else {
      auto expression = Operand(text, type);
      if (expression && i.opcode == "cvt" && expression->type.value.isScalar() &&
          type.value.isScalar() && expression->type.value.element().isBitLike() &&
          type.value.element().isBitLike() && type.spelling != "pred" &&
          expression->type.value.bitSize() > type.value.bitSize()) {
        // https://docs.nvidia.com/cuda/parallel-thread-execution/#operand-size-exceeding-instruction-type-size
        expression = Part(*expression, type, 0);
      } else if (expression && i.opcode!="mov") expression = Reinterpret(*expression, type);
      if (expression && ((i.opcode == "fma" && types.size() == 2 && n <= 2) ||
                         (mixed_add_sub && n == 1)) && type.value != result_type.value) {
        expression = Expression{Add(std::make_unique<v::ConvertOp>(result_type.value), {expression->value}, origin_).result(), result_type};
      }
      if (expression) { operands.push_back(*expression); labels.push_back(text); } else valid = false;
    }
  }
  if (In(i.opcode, {"addc", "subc", "madc"})) {
    if (!carry_) { Fail("missing_carry_definition", "Carry-consuming operation has no recorded carry definition"); valid = false; }
    else { operands.push_back(*carry_); labels.push_back("CC.CF"); }
  }
  if (!valid) { Invalidate(); return; }
  if (i.opcode == "cvt" && result_type.spelling == "ue8m0x2") {
    // The reference conversion (cuda_fp8.hpp, __nv_cvt_float_to_e8m0 and __nv_cvt_bfloat16raw_to_e8m0):
    // .rz keeps the biased exponent field and ignores the sign, so zero and subnormals give 0 (2^-127)
    // and NaN or infinity give 0xFF (NaN); .satfinite turns an infinity into 0xFE. Source a fills the
    // upper byte. .rp rounds |x| up to bf16 (an f32 NaN becomes 0x7FFF; __internal_float_to_bf16raw_ru),
    // then increments the exponent field when the bf16 mantissa is nonzero and 2^-127 < |x| < infinity;
    // .satfinite then turns a non-NaN 0xFF into 0xFE. (.relu is not defined for .ue8m0x2.)
    const bool f32 = source_type.spelling == "f32" && operands.size() == 2;
    const bool up = Has(i, "rp");
    if (!(Has(i, "rz") || up) || Has(i, "relu") || !(f32 || (source_type.spelling == "bf16x2" && operands.size() == 1))) {
      Fail("unsupported_ue8m0_conversion", "Only cvt.{rz,rp}{.satfinite}.ue8m0x2 from .f32 or .bf16x2 has an exact value model");
      Invalidate(); return;
    }
    std::vector<Expression> sources;
    if (f32) sources = {operands[1], operands[0]};
    else for (std::uint32_t n = 0; n < 2; ++n) {
      auto half = Part(operands[0], *PtxType("bf16"), 16 * n);
      if (!half) { Invalidate(); return; }
      sources.push_back(*half);
    }
    const Type element{v::ValueType::scalar(result_type.value.element()), "ue8m0", 8};
    Expression packed{{}, result_type};
    for (const auto &source : sources) {
      auto bits = Bits(source);
      if (!bits) { Invalidate(); return; }
      const auto type = bits->type;
      const auto binary = [&](v::BinaryOpcode opcode, const Expression &a, const Expression &b) {
        return Expression{Add(std::make_unique<v::BinaryOp>(opcode, type.value), {a.value, b.value}, origin_).result(), type};
      };
      const bool wide = type.bits == 32;
      const auto compare = [&](v::ComparePredicate predicate, const Expression &a, const char *b) {
        return Expression{Add(std::make_unique<v::CompareOp>(predicate, Pred().value),
                              {a.value, Constant(type, b).value}, origin_).result(), Pred()};
      };
      const auto select = [&](const Expression &condition, const Expression &a, const Expression &b) {
        return Expression{Add(std::make_unique<v::SelectOp>(type.value),
                              {condition.value, a.value, b.value}, origin_).result(), type};
      };
      // .rp: the bf16 pattern of |x| rounded up (an f32 source; a bf16 source is that pattern),
      // then its exponent field plus one when the mantissa is nonzero and 0x40 < |pattern| < 0x7F80.
      const auto rounded_up = [&] {
        const auto one = Constant(type, "1"), zero = Constant(type, "0");
        auto half = *bits;
        if (wide) {
          const auto magnitude = binary(v::BinaryOpcode::BitAnd, *bits, Constant(type, "2147483647"));
          const auto carry = select(compare(v::ComparePredicate::Less, magnitude, "2139095040"),
              select(compare(v::ComparePredicate::NotEqual, binary(v::BinaryOpcode::BitAnd, magnitude, Constant(type, "65535")), "0"),
                     one, zero), zero);
          half = select(compare(v::ComparePredicate::Greater, magnitude, "2139095040"), Constant(type, "32767"),
                        binary(v::BinaryOpcode::Add, binary(v::BinaryOpcode::ShiftRight, magnitude, Constant(U32(), "16")), carry));
        }
        const auto field = binary(v::BinaryOpcode::BitAnd, half, Constant(type, "32767"));
        const auto increment = select(compare(v::ComparePredicate::NotEqual, binary(v::BinaryOpcode::BitAnd, half, Constant(type, "127")), "0"),
            select(compare(v::ComparePredicate::Greater, field, "64"),
                   select(compare(v::ComparePredicate::Less, field, "32640"), one, zero), zero), zero);
        auto exponent = binary(v::BinaryOpcode::Add, binary(v::BinaryOpcode::BitAnd,
            binary(v::BinaryOpcode::ShiftRight, half, Constant(U32(), "7")), Constant(type, "255")), increment);
        if (Has(i, "satfinite"))
          exponent = select(compare(v::ComparePredicate::Equal, exponent, "255"),
                            select(compare(v::ComparePredicate::LessEqual, field, "32640"), Constant(type, "254"), exponent),
                            exponent);
        return exponent;
      };
      const auto toward_zero = [&] {
        auto exponent = binary(v::BinaryOpcode::BitAnd, binary(v::BinaryOpcode::ShiftRight, *bits, Constant(U32(), wide ? "23" : "7")),
                               Constant(type, "255"));
        if (Has(i, "satfinite")) {
          const auto infinity = Expression{Add(std::make_unique<v::CompareOp>(v::ComparePredicate::Equal, Pred().value),
              {binary(v::BinaryOpcode::BitAnd, *bits, Constant(type, wide ? "2147483647" : "32767")).value,
               Constant(type, wide ? "2139095040" : "32640").value}, origin_).result(), Pred()};
          exponent = Expression{Add(std::make_unique<v::SelectOp>(type.value),
              {infinity.value, Constant(type, "254").value, exponent.value}, origin_).result(), type};
        }
        return exponent;
      };
      const auto exponent = up ? rounded_up() : toward_zero();
      auto byte = Part(exponent, element, 0);
      if (!byte) { Invalidate(); return; }
      packed.components.push_back(*byte);
    }
    Bind(destinations[0], packed); return;
  }
  if (i.opcode == "mov" && (destination_vector ||
      Trim(module_.view(i.operands[1])).starts_with('{'))) {
    std::uint64_t result_bits = 0, source_bits = 0;
    for (const auto &item : result_types) result_bits += item.value.bitSize();
    for (std::size_t n = 0; n < operands.size(); ++n)
      source_bits += operands[n].type.value.bitSize();
    if (result_bits != source_bits || result_bits != types.front().value.bitSize()) {
      Fail("invalid_register_pack", "mov vector components do not exactly cover the PTX bit width"); Invalidate(); return;
    }
  }
  if (i.opcode == "mov") {
    Expression source = operands.front();
    if (operands.size() > 1) source = {{}, types.front(), operands};
    if (destinations.size() == 1) {
      if (source.type.value == result_types[0].value) Bind(destinations[0], source);
      else if (auto result = Reinterpret(source, result_types[0])) Bind(destinations[0], *result);
    } else {
      std::uint32_t bit = 0;
      for (std::size_t n = 0; n < destinations.size(); ++n) {
        if (destinations[n]!="_") {
          auto result = Part(source, result_types[n], bit);
          if (result) Bind(destinations[n], *result); else { Invalidate(); return; }
        }
        bit += static_cast<std::uint32_t>(result_types[n].value.bitSize());
      }
    }
    return;
  }
  if (In(i.opcode, {"min", "max"}) && Has(i, "xorsign")) {
    // min.xorsign.abs (PTX ISA, Floating Point Instructions: min; Half Precision: min): |d| is the
    // minimum of |a| and |b| and the sign bit of d is the XOR of the sign bits of a and b. On real
    // values (NaN inputs are outside the model) d = sign(b) * clamp(a, -|b|, |b|): for b >= 0 it is
    // a's sign times min(|a|, b); a zero a or b gives the real 0 whatever its sign bit. Lowered as
    // t = max(min(a, |b|), -|b|), d = select(b < 0, -t, t), which a constant b folds to one clamp.
    // max.xorsign.abs is not a function of the real values (max(|-0|, |b|) carries the sign bit of
    // -0), and .ftz/.NaN or packed forms change results outside the real model: all refused.
    if (i.opcode != "min" || !Has(i, "abs") || Has(i, "ftz") || Has(i, "NaN") || operands.size() != 2 ||
        result_type.elements != 1 || result_type.value.element().kind() != v::ElementKind::Floating) {
      Fail("unsupported_modifier", "Unsupported modifier 'xorsign' on '" + i.opcode + "' in this form"); Invalidate(); return;
    }
    const auto type = result_type.value;
    const auto unary = [&](v::UnaryOpcode op, v::Value x) {
      return Add(std::make_unique<v::UnaryOp>(op, type), {x}, origin_).result();
    };
    const auto binary = [&](v::BinaryOpcode op, v::Value x, v::Value y) {
      return Add(std::make_unique<v::BinaryOp>(op, type), {x, y}, origin_).result();
    };
    const auto zero = Add(std::make_unique<v::ConstantOp>(type, "0"), {}, origin_).result();
    const auto magnitude = unary(v::UnaryOpcode::Absolute, operands[1].value);
    const auto clamped = binary(v::BinaryOpcode::Maximum, binary(v::BinaryOpcode::Minimum, operands[0].value, magnitude),
                                unary(v::UnaryOpcode::Negate, magnitude));
    const auto negative = Add(std::make_unique<v::CompareOp>(v::ComparePredicate::Less, Pred().value),
                              {operands[1].value, zero}, origin_).result();
    const auto result = Add(std::make_unique<v::SelectOp>(type),
                            {negative, unary(v::UnaryOpcode::Negate, clamped), clamped}, origin_).result();
    Bind(destinations[0], {result, result_type});
    return;
  }
  if (result_type.elements > 1) {
    // abs/neg .f16x2/.bf16x2 apply the scalar operation to each half (PTX ISA, Half Precision
    // Floating-Point Instructions: abs, neg), like the arithmetic forms below.
    if (!In(i.opcode, {"add", "sub", "mul", "fma", "cvt", "min", "max", "abs", "neg"})) {
      Fail("unsupported_packed_operation", "Packed operation needs a defined scalar component mapping"); Invalidate(); return;
    }
    Expression packed{{}, result_type};
    const auto scalar_result = Type{v::ValueType::scalar(result_type.value.element()), result_type.spelling.substr(0, result_type.spelling.find('x')), result_type.bits};
    for (std::uint32_t n = 0; n < result_type.elements; ++n) {
      std::vector<Expression> components;
      if (i.opcode == "cvt" && source_type.elements == 1 && operands.size() == result_type.elements) {
        // Packed cvt.f16x2/e4m3x2/e5m2x2/e2m1x2.f32 places the
        // second source in the low component (bits [3:0] for e2m1x2).
        // https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt
        components.push_back(operands[result_type.elements - 1 - n]);
      } else for (auto operand : operands) {
        const auto scalar_source = Type{v::ValueType::scalar(operand.type.value.element()), operand.type.spelling.substr(0, operand.type.spelling.find('x')), operand.type.bits};
        auto part = Part(operand, scalar_source, n * operand.type.bits);
        if (!part) { Invalidate(); return; }
        components.push_back(*part);
      }
      packed.components.push_back({Operation("ptx." + i.opcode, "", {scalar_result}, components).result(), scalar_result});
    }
    Bind(destinations[0], packed); return;
  }
  if (In(i.opcode, {"min", "max"}) && operands.size() == 3) {
    auto partial = Expression{Operation("ptx." + i.opcode, "", {result_type}, {operands[0], operands[1]}).result(), result_type};
    operands = {partial, operands[2]};
  }
  if (i.opcode == "cvta") {
    // Explicit symbol/pointer origins already identify the addressed object.
    if (operands[0].value.pointer() && !operands[0].value.pointer()->identity.empty()) {
      Bind(destinations[0], operands[0]); return;
    }
  }
  if (i.opcode == "setp") {
    const std::vector<std::pair<std::string, v::ComparePredicate>> relations{
      {"eq",v::ComparePredicate::Equal},{"ne",v::ComparePredicate::NotEqual},
      {"lt",v::ComparePredicate::Less},{"le",v::ComparePredicate::LessEqual},
      {"gt",v::ComparePredicate::Greater},{"ge",v::ComparePredicate::GreaterEqual},
      {"lo",v::ComparePredicate::Less},{"ls",v::ComparePredicate::LessEqual},
      {"hi",v::ComparePredicate::Greater},{"hs",v::ComparePredicate::GreaterEqual},
      {"num",v::ComparePredicate::Ordered},{"nan",v::ComparePredicate::Unordered}};
    std::optional<v::ComparePredicate> relation;
    bool unordered = false;
    for (const auto& [name, value] : relations) {
      if (Has(i,name)) relation = value;
      if (In(name, {"eq","ne","lt","le","gt","ge"}) && Has(i,name+"u")) { relation = value; unordered = true; }
    }
    if (!relation) { Fail("unsupported_comparison", "Comparison relation is not modeled"); Invalidate(); return; }
    auto p = Expression{Add(std::make_unique<v::CompareOp>(*relation, Pred().value, Has(i,"ftz"), unordered),
        {operands[0].value,operands[1].value}, origin_).result(), Pred()};
    auto combine = [&](Expression condition) {
      if (operands.size() == 2) return condition;
      if (!(Has(i,"and") || Has(i,"or") || Has(i,"xor"))) throw std::invalid_argument("Missing predicate combination operator");
      auto op = Has(i,"and") ? v::BinaryOpcode::BitAnd : Has(i,"or") ? v::BinaryOpcode::BitOr : v::BinaryOpcode::BitXor;
      return Expression{Add(std::make_unique<v::BinaryOp>(op,Pred().value), {condition.value,operands[2].value},origin_).result(),Pred()};
    };
    Bind(destinations[0],combine(p));
    if (destinations.size() == 2) {
      auto q = Expression{Add(std::make_unique<v::UnaryOp>(v::UnaryOpcode::BitNot,Pred().value),{p.value},origin_).result(),Pred()};
      Bind(destinations[1],combine(q));
    }
    return;
  }
  // prmt (default mode) and bfi with constant controls read only some bits of their data
  // operands. A data operand whose unread bits come from an unassigned register (an unspecified
  // filler, e.g. mov.b32 {x, %undef} before the bytes are permuted or overwritten) is rebuilt with
  // those unread parts zero (DropUnreadBits): the instruction's result is the same for every
  // value of the unread bits, so it does not depend on the unspecified ones. Bits it reads
  // stay unspecified and are reported where a projection reaches them.
  if ((i.opcode == "prmt" && i.modifiers == std::vector<std::string>{"b32"} && operands.size() == 3) ||
      (i.opcode == "bfi" && operands.size() == 4 && (Has(i, "b32") || Has(i, "b64"))))
    for (std::size_t k = 0; k < 2; ++k)
      if (const auto mask = ReadMask(i.opcode, operands, k, ~std::uint64_t{0}))
        operands[k].value = DropUnreadBits(operands[k].value, *mask);
  if (Has(i, "cc")) result_types.push_back(Pred());
  std::string mnemonic = i.opcode;
  for (const auto &modifier : i.modifiers) mnemonic += '.' + modifier;
  const auto &node = Operation("ptx." + i.opcode, mnemonic, result_types, operands, std::move(labels));
  for (std::size_t n = 0; n < destinations.size(); ++n) Bind(destinations[n], {node.result(n), result_types[n]});
  if (Has(i, "cc")) carry_ = Expression{node.result(result_types.size() - 1), Pred()};
}


// PTX ISA 9.7.6.3 (Alternate Floating Point Instructions: mul, PTX ISA 9.4, sm_100a/sm_103a):
//   mul{.rnd}{.satfinite}.dtype.atype.ctype d, a, c;  .dtype = {.e5m2x4, .e4m3x4};
//   .atype = .ctype = {.e5m2x4, .e4m3x4, .e3m2x4, .e2m3x4, .e2m1x4, .e2m1p4x4, .ue8m0x4}; .rnd = {.rn}
// Semantics: lane i of a (bits [8i, 8i+8) for the 8-bit types; bits [4i, 4i+4) of a .b16 a for
// .e2m1x4) and lane i of c are multiplied, d[i] = iA[i] * iC[i]; the product is computed to infinite
// precision and rounded to the nearest destination value (ties to even); with .satfinite a
// magnitude above the destination's MAX_NORM gives the sign-preserved MAX_NORM. d is a .b32 of four
// destination bytes, lane i at bits [8i, 8i+8).
// Lowering, for .dtype in {e4m3x4, e5m2x4}, .atype/.ctype in {e4m3x4, e5m2x4, e2m1x4} and .satfinite:
// each lane widened exactly to f32, one f32 multiply, then cvt.rn.satfinite to the destination
// format. Exact: the factors have at most 4 significant bits (e4m3: 4, e5m2: 3, e2m1: 2) and
// exponents within [-16, 15], so the product has at most 8 significant bits and magnitude within
// [2^-34, 2^32]: the f32 product is the infinite-precision product, and the single conversion is
// the instruction's one rounding with its saturation. NaN or infinite inputs are outside the
// finite-input model. The other formats (e3m2, e2m3, e2m1p4, ue8m0) and the form without
// .satfinite (e4m3x4 overflow becomes NaN) are refused. O(1) nodes.
void ValueTemplateExtractor::AlternateMul() {
  const auto &i = *instruction_;
  std::vector<std::string> types;
  bool satfinite = false, rn = false;
  for (const auto &m : i.modifiers) {
    if (m == "satfinite" && !satfinite) satfinite = true;
    else if (m == "rn" && !rn) rn = true;
    else types.push_back(m);
  }
  const auto lane_format = [](const std::string &t) -> std::optional<std::string> {
    if (t == "e4m3x4" || t == "e5m2x4" || t == "e2m1x4") return t.substr(0, 4);
    return std::nullopt;
  };
  if (types.size() != 3 || !In(types[0], {"e4m3x4", "e5m2x4"}) || !lane_format(types[1]) || !lane_format(types[2]) ||
      !satfinite || i.operands.size() != 3) {
    Fail("unsupported_modifier", "Only mul{.rn}.satfinite.{e4m3x4,e5m2x4}.{e4m3x4,e5m2x4,e2m1x4}.{e4m3x4,e5m2x4,e2m1x4} "
         "has an exact value model");
    Invalidate(); return;
  }
  const auto destination = *PtxType(types[0].substr(0, 4));
  const auto f32 = *PtxType("f32");
  std::array<std::vector<Expression>, 2> lanes;
  for (unsigned k = 0; k < 2; ++k) {
    const auto format = *lane_format(types[1 + k]);
    const bool nibbles = format == "e2m1";
    auto source = Operand(std::string(Trim(module_.view(i.operands[1 + k]))), *PtxType(nibbles ? "b16" : "b32"));
    if (source) source = Reinterpret(*source, *PtxType(nibbles ? "b16" : "b32"));
    if (!source) { Invalidate(); return; }
    for (unsigned lane = 0; lane < 4; ++lane) {
      auto part = Part(*source, *PtxType(format), (nibbles ? 4 : 8) * lane);
      if (!part) { Invalidate(); return; }
      lanes[k].push_back({Add(std::make_unique<v::ConvertOp>(f32.value), {part->value}, origin_).result(), f32});
    }
  }
  v::ArithmeticAttributes nearest;
  nearest.rounding = v::RoundingMode::NearestEven;
  // d as two 16-bit halves of two destination bytes each (lane 0 lowest), the register form of
  // cvt.rn.satfinite.{e4m3x2,e5m2x2}.f32 pairs: the same bytes in the same little-endian order.
  Expression packed{{}, *PtxType("b32")};
  for (unsigned half = 0; half < 2; ++half) {
    Expression pair{{}, *PtxType("b16")};
    for (unsigned lane = 2 * half; lane < 2 * half + 2; ++lane) {
      const auto product = Add(std::make_unique<v::BinaryOp>(v::BinaryOpcode::Multiply, f32.value, nearest),
                               {lanes[0][lane].value, lanes[1][lane].value}, origin_).result();
      const auto rounded = Add(std::make_unique<v::ConvertOp>(destination.value,
          v::ConversionAttributes{v::RoundingMode::NearestEven, false, false, true}), {product}, origin_).result();
      pair.components.push_back({rounded, destination});
    }
    packed.components.push_back(std::move(pair));
  }
  Bind(Trim(module_.view(i.operands[0])), packed);
}

// dp4a.atype.btype d, a, b, c (.atype = .btype = {.u32, .s32}; PTX ISA, Integer Arithmetic
// Instructions: dp4a): "d = c; Va = extractAndSignOrZeroExt_4(a, .atype); Vb = ...(b, .btype);
// for (i = 0; i < 4; ++i) { d += Va[i] * Vb[i]; }", c and d of type .u32 when both types are .u32,
// else .s32. Lowered as exactly that chain of 32-bit integer multiplies and adds (modulo 2^32, as
// add/mul.lo on the 32-bit type) over the bytes of a and b, each sign- or zero-extended to 32
// bits. A byte known to be 0 contributes no term and a known 1 no multiply (x*0 = 0, x*1 = x);
// a known zero c starts the sum at the first term. O(1) nodes.
void ValueTemplateExtractor::Dp4a() {
  const auto &i = *instruction_;
  // A known operand's 32 bits, 0 <= w < 2^32, whatever congruent representative Known gives.
  const auto Word32 = [](const Integer &x) {
    const Integer modulus = Integer(1) << 32;
    Integer w = x % modulus;
    return w < 0 ? Integer(w + modulus) : w;
  };
  if (i.modifiers.size() != 2 || !In(i.modifiers[0], {"u32", "s32"}) || !In(i.modifiers[1], {"u32", "s32"}) ||
      i.operands.size() != 4) {
    Fail("unsupported_operation", "dp4a needs .atype.btype in {.u32, .s32} and operands d, a, b, c"); Invalidate(); return;
  }
  const std::array<bool, 2> sign{i.modifiers[0] == "s32", i.modifiers[1] == "s32"};
  const auto type = *PtxType(sign[0] || sign[1] ? "s32" : "u32");
  const auto text = [&](unsigned n) { return std::string(Trim(module_.view(i.operands[n]))); };
  std::array<std::optional<Expression>, 2> sources;
  std::array<std::optional<Integer>, 2> known;
  for (unsigned k = 0; k < 2; ++k) {
    sources[k] = Operand(text(1 + k), *PtxType(i.modifiers[k]));
    if (sources[k]) sources[k] = Reinterpret(*sources[k], *PtxType(i.modifiers[k]));
    if (!sources[k]) { Invalidate(); return; }
    known[k] = Known(text(1 + k), cohort_template);
    if (known[k]) known[k] = Word32(*known[k]);
  }
  auto accumulator = Operand(text(3), type);
  if (accumulator) accumulator = Reinterpret(*accumulator, type);
  if (!accumulator) { Invalidate(); return; }
  const auto known_c = Known(text(3), cohort_template);
  const auto binary = [&](v::BinaryOpcode opcode, const Expression &x, const Expression &y) {
    return Expression{Add(std::make_unique<v::BinaryOp>(opcode, type.value), {x.value, y.value}, origin_).result(), type};
  };
  std::optional<Expression> sum;
  if (!known_c || Word32(*known_c) != 0) sum = *accumulator;
  for (unsigned byte = 0; byte < 4; ++byte) {
    std::array<std::optional<Integer>, 2> constant;
    std::array<std::optional<Expression>, 2> factor;
    for (unsigned k = 0; k < 2; ++k) {
      if (known[k]) {
        Integer value = (*known[k] >> (8 * byte)) & 0xff;
        if (sign[k] && value >= 128) value -= 256;
        constant[k] = value;
        continue;
      }
      auto part = Part(*sources[k], *PtxType(sign[k] ? "s8" : "u8"), 8 * byte);
      if (!part) { Invalidate(); return; }
      factor[k] = Expression{Add(std::make_unique<v::ConvertOp>(type.value), {part->value}, origin_).result(), type};
    }
    if ((constant[0] && *constant[0] == 0) || (constant[1] && *constant[1] == 0)) continue;
    std::optional<Expression> term;
    if (constant[0] && constant[1]) term = Constant(type, (*constant[0] * *constant[1]).convert_to<std::string>());
    else {
      const auto &variable = factor[0] ? *factor[0] : *factor[1];
      const auto &other = constant[0] ? constant[0] : constant[1];
      if (factor[0] && factor[1]) term = binary(v::BinaryOpcode::Multiply, *factor[0], *factor[1]);
      else if (*other == 1) term = variable;
      else term = binary(v::BinaryOpcode::Multiply, variable, Constant(type, other->convert_to<std::string>()));
    }
    sum = sum ? binary(v::BinaryOpcode::Add, *sum, *term) : *term;
  }
  Bind(text(0), sum ? *sum : Constant(type, "0"));
}

// The integer value of a constant node (no conversion, pointer, index or thread selection).
std::optional<std::uint64_t> ValueTemplateExtractor::ConstantBits(const v::Value &value) const {
  if (!value.isBare() || value.pointer()) return {};
  const auto *constant = dynamic_cast<const v::ConstantOp *>(&graph_.definingNode(value).operation());
  if (!constant || constant->pointer()) return {};
  const auto parsed = ParseInteger(constant->literal());
  if (!parsed) return {};
  return (*parsed & Integer(UINT64_MAX)).convert_to<std::uint64_t>();
}
// The bits of data operand `k` (0: a, 1: b) that prmt.b32 d, a, b, c (default mode) or
// bfi d, a, b, c, len reads for the result bits in `result`, from their constant controls:
// prmt result byte j is byte c[4j+2:4j] of {b, a} (bit 4j+3 replicates that byte's sign bit,
// still that byte); bfi takes bits [pos, pos+len) from a's low bits and the others from b, pos
// and len being the low 8 bits of c and len (PTX ISA, bfi and prmt). Nothing when a control is not
// a constant. O(1).
std::optional<std::uint64_t> ValueTemplateExtractor::ReadMask(const std::string &opcode, const std::vector<Expression> &operands,
                                                            std::size_t k, std::uint64_t result) const {
  if (opcode == "prmt") {
    const auto selector = ConstantBits(operands[2].value);
    if (!selector) return {};
    std::uint64_t mask = 0;
    for (unsigned byte = 0; byte < 4; ++byte) {
      if (!((result >> (8 * byte)) & 0xff)) continue;
      const unsigned source = (*selector >> (4 * byte)) & 7;
      if ((source < 4) == (k == 0)) mask |= std::uint64_t{0xff} << (8 * (source & 3));
    }
    return mask;
  }
  const auto position = ConstantBits(operands[2].value), length = ConstantBits(operands[3].value);
  const auto width = operands[1].type.value.bitSize();
  if (!position || !length || (width != 32 && width != 64)) return {};
  const std::uint64_t pos = *position & 0xff, len = *length & 0xff;
  const std::uint64_t all = width == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << width) - 1;
  std::uint64_t field = 0;
  if (len && pos < width) {
    const std::uint64_t bits = std::min<std::uint64_t>(len, width - pos);
    field = (bits == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << bits) - 1) << pos;
  }
  if (k == 1) return result & all & ~field;
  return pos < width ? ((result & field) >> pos) : 0;
}
// Whether `value`'s cone (operands, at most 32 levels) holds an unassigned register's value.
// Memoized per node instance (unassigned_cone_) unless a limit cut the search (32 levels, 4096
// visits per query).
bool ValueTemplateExtractor::ReachesUnassigned(const v::Value &value, unsigned depth) const {
  bool truncated = false;
  unassigned_visits_ = 0;
  return ReachesUnassignedSearch(value, depth, truncated);
}
bool ValueTemplateExtractor::ReachesUnassignedSearch(const v::Value &value, unsigned depth, bool &truncated) const {
  // At most 4096 visits per query: an exhausted search answers no (nothing is rebuilt).
  if (depth > 32 || ++unassigned_visits_ > 4096) { truncated = true; return false; }
  const std::pair key{value.nodeId(), value.instanceIndex()};
  if (const auto found = unassigned_cone_.find(key); found != unassigned_cone_.end()) return found->second;
  bool reaches = false, cut = false;
  const auto &node = graph_.definingNode(value);
  if (const auto *opaque = dynamic_cast<const v::OpaqueValueOp *>(&node.operation()))
    reaches = opaque->provenance().starts_with("unassigned register ");
  else
    for (const auto &operand : graph_.instance(value).operands)
      if ((reaches = ReachesUnassignedSearch(operand, depth + 1, cut))) break;
  if (reaches || !cut) unassigned_cone_.emplace(key, reaches);
  truncated = truncated || cut;
  return reaches;
}
// `value` with the parts that no bit of `mask` reads replaced by zero, through bitwise or, xor
// and and, shifts by a constant, zero extensions and truncations, bitcasts, and prmt and bfi with
// constant controls (ReadMask); the result equals `value` on every bit of `mask`. Only a cone
// that reaches an unassigned register is rebuilt; any other node is kept. O(rebuilt nodes).
v::Value ValueTemplateExtractor::DropUnreadBits(const v::Value &value, std::uint64_t mask, unsigned depth) {
  if (depth > 32 || !value.isBare() || value.pointer())
    return value;
  const auto type = value.type(graph_);
  if (!type.isScalar() || !type.element().isBitLike() || type.bitSize() > 64 || type.bitSize() == 0) return value;
  const std::uint64_t all = type.bitSize() == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << type.bitSize()) - 1;
  mask &= all;
  if (!ReachesUnassigned(value)) return value;
  if (!mask) return Add(std::make_unique<v::ConstantOp>(type, "0"), {}, origin_).result();
  const auto &node = graph_.definingNode(value);
  const auto &op = node.operation();
  const auto operands = graph_.instance(value).operands;
  std::vector<v::Value> rebuilt = operands;
  bool changed = false;
  const auto drop = [&](std::size_t index, std::uint64_t operand_mask) {
    rebuilt[index] = DropUnreadBits(operands[index], operand_mask, depth + 1);
    changed = changed || !(rebuilt[index] == operands[index]);
  };
  std::unique_ptr<v::Operation> copy;
  if (const auto *binary = dynamic_cast<const v::BinaryOp *>(&op); binary && operands.size() == 2) {
    const auto opcode = binary->opcode();
    const auto amount = ConstantBits(operands[1]);
    if (opcode == v::BinaryOpcode::BitOr || opcode == v::BinaryOpcode::BitXor) {
      drop(0, mask); drop(1, mask);
    } else if (opcode == v::BinaryOpcode::BitAnd) {
      const auto left = ConstantBits(operands[0]), right = ConstantBits(operands[1]);
      drop(0, mask & right.value_or(all)); drop(1, mask & left.value_or(all));
    } else if (opcode == v::BinaryOpcode::ShiftLeft && amount && *amount < type.bitSize()) {
      drop(0, mask >> *amount);
    } else if (opcode == v::BinaryOpcode::ShiftRight && amount && *amount < type.bitSize() &&
               type.element().kind() != v::ElementKind::SignedInteger) {
      drop(0, (mask << *amount) & all);
    } else {
      return value;
    }
    if (changed) copy = std::make_unique<v::BinaryOp>(opcode, type, binary->attributes());
  } else if (dynamic_cast<const v::BitcastOp *>(&op) && operands.size() == 1 &&
             operands[0].type(graph_).isScalar() && operands[0].type(graph_).bitSize() == type.bitSize()) {
    drop(0, mask);
    if (changed) copy = std::make_unique<v::BitcastOp>(type);
  } else if (const auto *convert = dynamic_cast<const v::ConvertOp *>(&op); convert && operands.size() == 1) {
    // Integer zero extension (an unsigned or bit source) or truncation reads the source bits
    // below the narrower width.
    const auto source = operands[0].type(graph_);
    if (!source.isScalar() || !source.element().isBitLike() || source.bitSize() > 64 ||
        (source.bitSize() < type.bitSize() && source.element().kind() == v::ElementKind::SignedInteger) ||
        convert->attributes() != v::ConversionAttributes{})
      return value;
    const std::uint64_t narrow = std::min(source.bitSize(), type.bitSize());
    drop(0, mask & (narrow == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << narrow) - 1));
    if (changed) copy = std::make_unique<v::ConvertOp>(type, convert->attributes());
  } else if (const auto *ptx = dynamic_cast<const v::PtxScalarOp *>(&op);
             ptx && ((ptx->opcode() == v::PtxScalarOpcode::BytePermute && operands.size() == 3 &&
                      ptx->attributes().modifiers == std::vector<std::string>{"b32"}) ||
                     (ptx->opcode() == v::PtxScalarOpcode::BitInsert && operands.size() == 4)) &&
             !ptx->attributes().carry_in && !ptx->attributes().carry_out) {
    std::vector<Expression> expressions;
    for (const auto &operand : operands) expressions.push_back({operand, Type{operand.type(graph_), "", 0}});
    const std::string opcode = ptx->opcode() == v::PtxScalarOpcode::BytePermute ? "prmt" : "bfi";
    for (std::size_t k = 0; k < 2; ++k) {
      const auto read = ReadMask(opcode, expressions, k, mask);
      if (!read) return value;
      drop(k, *read);
    }
    if (changed) {
      const auto results = ptx->resultTypes();
      copy = std::make_unique<v::PtxScalarOp>(ptx->opcode(), ptx->sourceType(),
                                              std::vector<v::ValueType>(results.begin(), results.end()), ptx->attributes());
    }
  } else {
    return value;
  }
  if (!changed) return value;
  return Add(std::move(copy), std::move(rebuilt), origin_).result(value.resultIndex());
}

} // namespace
} // namespace sentryward::frontend::ptx
