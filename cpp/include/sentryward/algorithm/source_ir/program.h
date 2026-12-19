#pragma once
#include "sentryward/algorithm/base/template_records.h"
#include "sentryward/algorithm/base/record_delta.h"

#include <cstdint>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sentryward/algorithm/base/source_location.h"
#include "sentryward/algorithm/base/strong_id.h"
#include "sentryward/algorithm/source_ir/operation.h"

namespace sentryward::algorithm {

struct ActorInfo final {
  ActorId id;
  CtaId cta;
  WarpId warp;
  std::uint32_t lane;

  friend bool operator==(const ActorInfo&, const ActorInfo&) = default;
};

struct PtxOrigin final {
  // PTX site identity, independent of a potentially shared .loc debug mapping.
  SharedString file;
  std::uint32_t instruction_index;
  // Per-thread visits to this static site, including predicated-off visits.
  std::uint32_t occurrence;
  SharedString opcode;

  friend bool operator==(const PtxOrigin&, const PtxOrigin&) = default;
};

struct SourceInstruction final {
  InstId id;
  ActorId actor;
  SourceLocation location;
  SourceOp op;
  std::optional<PtxOrigin> ptx_origin = std::nullopt;

  friend bool operator==(const SourceInstruction&,
                         const SourceInstruction&) = default;
};


struct SourceRecordCodec {
  struct Binding {
    InstId id; ActorId actor; AddressId address; std::uint32_t occurrence;
    SharedArray<std::uint32_t> operands{};
    friend bool operator==(const Binding&,const Binding&)=default;
  };
  struct Delta {
    std::array<std::int64_t, 4> fields{};
    std::vector<std::int64_t> operands;
    Delta() = default;
    Delta(std::initializer_list<std::int64_t> values) {
      if (values.size() != fields.size()) throw std::invalid_argument("source binding delta width");
      std::copy(values.begin(), values.end(), fields.begin());
    }
    std::int64_t operator[](std::size_t i) const { return fields[i]; }
    friend bool operator==(const Delta&, const Delta&) = default;
  };
  static std::optional<Delta> difference(const Binding& a,const Binding& b) {
    Delta result{std::int64_t(b.id.value())-a.id.value(),std::int64_t(b.actor.value())-a.actor.value(),
                 std::int64_t(b.address.value())-a.address.value(),std::int64_t(b.occurrence)-a.occurrence};
    if (a.operands.size() != b.operands.size()) return {};
    for (std::size_t i = 0; i < a.operands.size(); ++i)
      result.operands.push_back(std::int64_t(b.operands[i]) - a.operands[i]);
    return result;
  }
  static std::optional<Binding> translate(const Binding& base,const Delta& delta,std::size_t index) {
    std::array<std::uint32_t,4> fields{base.id.value(),base.actor.value(),base.address.value(),base.occurrence};
    for(std::size_t i=0;i<fields.size();++i) {
      const auto value=TranslateField(fields[i],delta[i],index);
      if(!value)return {};
      fields[i]=*value;
    }
    auto operands = TranslateArray(base.operands, delta.operands, index);
    if (!operands) return {};
    return Binding{InstId(fields[0]),ActorId(fields[1]),AddressId(fields[2]),fields[3],std::move(*operands)};
  }
  // base + i*a + j*b, field by field, with the operands rewritten once; nullopt when a final field
  // is out of range. It agrees with translate(translate(base, a, i), b, j) whenever that succeeds,
  // and also accepts an out-of-range intermediate translate(base, a, i).
  static std::optional<Binding> translate(const Binding& base,const Delta& a,std::size_t i,const Delta& b,std::size_t j) {
    std::array<std::uint32_t,4> fields{base.id.value(),base.actor.value(),base.address.value(),base.occurrence};
    for(std::size_t k=0;k<fields.size();++k) {
      const auto value=TranslateField(fields[k],a[k],i,b[k],j);
      if(!value)return {};
      fields[k]=*value;
    }
    auto operands=TranslateArray(base.operands,a.operands,i,b.operands,j);
    if(!operands)return {};
    return Binding{InstId(fields[0]),ActorId(fields[1]),AddressId(fields[2]),fields[3],std::move(*operands)};
  }
  // The operands in binding order: `visit(id)` for every operand held by the operation (and its
  // effects' predecessor references), `accesses(array)` for each effect's access array, whose
  // endpoints are the next array.size() operands (one per access).
  template<class Visit, class Accesses>
  static void walkOperands(SourceOp& operation, Visit visit, Accesses accesses) {
    const auto references = [&](auto& refs) { for (auto& ref : refs) visit(ref.instruction); };
    std::visit([&](auto& op) {
      if constexpr (requires { op.async_id; }) visit(op.async_id);
      if constexpr (requires { op.state; }) visit(op.state);
      if constexpr (requires { op.sync_id; }) visit(op.sync_id);
      if constexpr (requires { op.result; }) { if (op.result) visit(*op.result); }
      if constexpr (requires { op.requirements; }) references(op.requirements);
      if constexpr (requires { op.completion_requires; }) references(op.completion_requires);
      if constexpr (requires { op.effects; }) for (auto& effect : op.effects) {
        references(effect.predecessors);
        accesses(effect.accesses);
      }
    }, operation);
  }
  template<class Visit>
  static void visitOperands(SourceOp& operation, Visit visit) {
    walkOperands(operation, visit, [&](SharedArray<MemoryEffect>& accesses) {
      accesses = accesses.transformed([&](std::size_t, MemoryEffect access) {
        std::visit([&](auto& endpoint) {
          if constexpr (requires { endpoint.actor; }) visit(endpoint.actor);
          else visit(endpoint);
        }, access.endpoint);
        return access;
      });
    });
  }
  static bool split(SourceInstruction& inst,Binding& binding){
    auto* load=std::get_if<ImmediateLoad>(&inst.op);
    auto* store=std::get_if<ImmediateStore>(&inst.op);
    binding={inst.id,inst.actor,load?load->address:store?store->address:AddressId{},inst.ptx_origin?inst.ptx_origin->occurrence:0};
    std::vector<std::uint32_t> operands;
    visitOperands(inst.op, [&](auto& id) { operands.push_back(id.value()); id = std::remove_reference_t<decltype(id)>{}; });
    binding.operands = std::move(operands);
    inst.id=InstId{};inst.actor=ActorId{};
    if(load)load->address=AddressId{};else if(store)store->address=AddressId{};
    if(inst.ptx_origin)inst.ptx_origin->occurrence=0;
    return true;
  }
  static void bind(SourceInstruction& inst,const Binding& binding){
    bindFields(inst,binding);
    std::size_t i = 0;
    visitOperands(inst.op, [&](auto& id) { id = std::remove_reference_t<decltype(id)>(binding.operands.at(i++)); });
  }
  // bind() except the access endpoints, which keep the split prototype's cleared values: for a
  // reader of everything but where accesses point (it does not copy the access arrays).
  static void bindExceptAccessEndpoints(SourceInstruction& inst,const Binding& binding){
    bindFields(inst,binding);
    std::size_t i = 0;
    walkOperands(inst.op, [&](auto& id) { id = std::remove_reference_t<decltype(id)>(binding.operands.at(i++)); },
                 [&](const SharedArray<MemoryEffect>& accesses) { i += accesses.size(); });
  }
  static void bindFields(SourceInstruction& inst,const Binding& binding){
    inst.id=binding.id;inst.actor=binding.actor;
    if(inst.ptx_origin)inst.ptx_origin->occurrence=binding.occurrence;
    if(auto* load=std::get_if<ImmediateLoad>(&inst.op))load->address=binding.address;
    else if(auto* store=std::get_if<ImmediateStore>(&inst.op))store->address=binding.address;
  }
  // The binding split() returns for bind(prototype, binding) of a split prototype: bind()
  // ignores the fields the prototype has no slot for and split() clears them.
  static void normalize(const SourceInstruction& prototype, Binding& binding) {
    if (!std::holds_alternative<ImmediateLoad>(prototype.op) &&
        !std::holds_alternative<ImmediateStore>(prototype.op))
      binding.address = AddressId{};
    if (!prototype.ptx_origin) binding.occurrence = 0;
  }
  static SharedString opcode(const SourceInstruction& inst) {
    return inst.ptx_origin ? inst.ptx_origin->opcode : SharedString{};
  }
  static std::size_t effectCount(const SourceInstruction& inst) {
    if (const auto* op = std::get_if<AsyncOp>(&inst.op)) return op->effects.size();
    return std::holds_alternative<ImmediateLoad>(inst.op) ||
           std::holds_alternative<ImmediateStore>(inst.op) ? 1 : 0;
  }
  static std::size_t hash(const SourceInstruction& inst){
    auto h=static_cast<std::size_t>(TagOf(inst.op));
    HashCombine(h,std::hash<std::string_view>{}(inst.location.file.view()));
    HashCombine(h,inst.location.line);HashCombine(h,inst.location.column);
    std::visit([&](const auto& op) {
      if constexpr(requires {op.barrier.value();})HashCombine(h,op.barrier.value());
      if constexpr(requires {op.state.value();})HashCombine(h,op.state.value());
      if constexpr(requires {op.sync_id.value();})HashCombine(h,op.sync_id.value());
      if constexpr(requires {op.bytes;})HashCombine(h,op.bytes);
      if constexpr(requires {op.arrivals;})HashCombine(h,op.arrivals);
      if constexpr(requires {op.expected_arrivals;})HashCombine(h,op.expected_arrivals);
      if constexpr(requires {op.parity;})HashCombine(h,op.parity);
      if constexpr(requires {op.lane_mask;})HashCombine(h,op.lane_mask);
      if constexpr(requires {op.memory_ordering;})HashCombine(h,op.memory_ordering);
      if constexpr(requires {op.result.has_value();}) {
        HashCombine(h,op.result.has_value());if(op.result)HashCombine(h,op.result->value());
      }
      if constexpr(requires {op.time_hint_ns.has_value();}) {
        HashCombine(h,op.time_hint_ns.has_value());if(op.time_hint_ns)HashCombine(h,*op.time_hint_ns);
      }
    },inst.op);
    if(inst.ptx_origin){
      HashCombine(h,std::hash<std::string_view>{}(inst.ptx_origin->file.view()));
      HashCombine(h,inst.ptx_origin->instruction_index);
      HashCombine(h,std::hash<std::string_view>{}(inst.ptx_origin->opcode.view()));
    }
    return h;
  }
};
using SourceInstructions=TemplateRecords<SourceInstruction,SourceRecordCodec>;

// The identity fields of one source record, read without reconstructing its operands
// (the record's at() would copy and rebind every operand). O(log segments).
struct SourceHeader final {
  InstId id;
  ActorId actor;
  std::size_t operation = 0; // the SourceOp alternative's SourceOpTag
  // The PTX instruction index and occurrence, for a record with a PTX origin.
  std::optional<std::pair<std::uint32_t, std::uint32_t>> origin;
};
inline SourceHeader HeaderOf(const SourceInstructions& instructions, std::size_t index) {
  return instructions.header(index, [](const SourceInstruction& prototype, const SourceRecordCodec::Binding* binding,
                                       const SourceRecordCodec::Delta* delta, std::size_t member,
                                       const SourceRecordCodec::Delta* step, std::size_t iteration) {
    SourceHeader header{prototype.id, prototype.actor, static_cast<std::size_t>(TagOf(prototype.op)), std::nullopt};
    std::uint32_t occurrence = prototype.ptx_origin ? prototype.ptx_origin->occurrence : 0;
    if (binding) {
      // As SourceRecordCodec::translate (member, then iteration repetition), then bind.
      const auto moved = [&](std::uint32_t base, std::size_t field) {
        return static_cast<std::uint32_t>(base + (delta ? (*delta)[field] * std::int64_t(member) : 0) +
                                          (step ? (*step)[field] * std::int64_t(iteration) : 0));
      };
      header.id = InstId(moved(binding->id.value(), 0));
      header.actor = ActorId(moved(binding->actor.value(), 1));
      occurrence = moved(binding->occurrence, 3);
    }
    if (prototype.ptx_origin) header.origin = std::pair{prototype.ptx_origin->instruction_index, occurrence};
    return header;
  });
}

enum class SourceEdgeKind {
  kProgramOrder,
  kCompleteBeforeIssue,
};

struct SourceEdge final {
  InstId from;
  InstId to;
  SourceEdgeKind kind;

  friend bool operator==(const SourceEdge&, const SourceEdge&) = default;
};

struct SourceEdgeCodec {
  using Binding=std::array<InstId,2>;
  using Delta=std::array<std::int64_t,2>;
  static bool split(SourceEdge& edge,Binding& binding) {
    binding={edge.from,edge.to};edge.from=InstId{};edge.to=InstId{};return true;
  }
  static void bind(SourceEdge& edge,const Binding& binding){edge.from=binding[0];edge.to=binding[1];}
  static std::size_t hash(const SourceEdge& edge){return static_cast<std::size_t>(edge.kind);}
  static std::optional<Delta> difference(const Binding& a,const Binding& b) {
    return Delta{std::int64_t(b[0].value())-a[0].value(),std::int64_t(b[1].value())-a[1].value()};
  }
  static std::optional<Binding> translate(const Binding& base,const Delta& delta,std::size_t i) {
    auto translated=SourceRecordCodec::translate({base[0],ActorId(base[1].value()),AddressId{},0},
        {delta[0],delta[1],0,0},i);
    if(!translated)return {};
    return Binding{translated->id,InstId(translated->actor.value())};
  }
};
using SourceEdges=TemplateRecords<SourceEdge,SourceEdgeCodec>;

// The edges in declaration order, expanded family by family: O(edges) translations, without the
// per-edge lookup of at(i).
inline std::vector<SourceEdge> ExpandEdges(const SourceEdges& edges) {
  std::vector<SourceEdge> expanded(edges.size());
  std::size_t covered=0;
  edges.forEachAffineColumn([&](const SourceEdge& value,const SourceEdgeCodec::Delta& delta,
      std::size_t first,std::size_t stride,std::size_t count) {
    auto edge=value;SourceEdgeCodec::Binding base{};SourceEdgeCodec::split(edge,base);
    expanded[first]=value;
    for(std::size_t member=1;member<count;++member) {
      const auto binding=SourceEdgeCodec::translate(base,delta,member);
      if(!binding)throw std::logic_error("invalid compressed record binding");
      SourceEdgeCodec::bind(edge,*binding);expanded[first+stride*member]=edge;
    }
    covered+=count;
  });
  if(covered!=expanded.size())throw std::logic_error("source edge families do not cover every edge");
  return expanded;
}

struct CollectiveSpec final {
  SyncId sync_id;
  std::vector<ActorId> expected_participants;
  // A mask denotes one local warp; no mask permits a fixed cross-CTA group.
  std::optional<std::uint32_t> lane_mask;

  friend bool operator==(const CollectiveSpec&,
                         const CollectiveSpec&) = default;
};

// A thread that exits instead of arriving at `phase` (and every later phase) of
// a CTA-wide named barrier: bar.sync, barrier.sync or bar.red without a thread
// count. The phase cannot complete before the thread exits after `exit`, its
// terminal instruction. Exits release nothing, so the gate is a scheduling
// obligation for the well-synchronization checker, never an ordering edge.
//
// With `cluster_gate` set, the gate is a thread that exits instead of arriving at a
// barrier.cluster phase (PTX ISA barrier.cluster.wait: "wait for all non-exited
// threads of the cluster"): that phase's completion is the cluster gate's completion
// (an AsyncOp the lowering joins the phase's arrivals into); `barrier` and `phase`
// then only name it in reports.
struct ExitGate final {
  BarrierLifetimeId barrier;
  std::uint32_t phase;
  InstId exit;
  std::optional<InstId> cluster_gate = std::nullopt;

  friend bool operator==(const ExitGate&, const ExitGate&) = default;
};

struct SourceProgram final {
  std::vector<ActorInfo> actors = {};
  SourceInstructions instructions = {};
  SourceEdges edges = {};
  std::vector<CollectiveSpec> collectives = {};
  std::vector<EndpointDependency> dependencies = {};
  std::vector<ExitGate> exit_gates = {};

  friend bool operator==(const SourceProgram&, const SourceProgram&) = default;
};

}  // namespace sentryward::algorithm
