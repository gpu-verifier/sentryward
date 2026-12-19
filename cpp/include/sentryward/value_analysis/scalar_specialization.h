#pragma once
#include "sentryward/value_ir/graph.h"
#include "sentryward/value_ir/operations.h"
#include "sentryward/value_ir/native_matrix.h"
#include "sentryward/value_ir/type_conversion.h"
#include "sentryward/equivalence/constant_values.h"
#include "sentryward/value_analysis/unit_lifting.h"
#include <array>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <tuple>

namespace sentryward::value_analysis {
// The constant `source` read through the type edge `conversion` at `target_type`: the step
// "Bitcast(src -> dst)" or "Convert <attributes>(src -> dst)" evaluated by
// equivalence::constantValue. nullopt when that conversion is not exact.
inline std::optional<equivalence::ConstantValue> constantThroughConversion(
    const equivalence::ConstantValue& source,const value_ir::TypeConversion& conversion,
    const std::string& target_type) {
  std::string operation=conversion.spec->kind==value_ir::TypeConversionKind::Bitcast?"Bitcast":"Convert";
  if(conversion.spec->kind==value_ir::TypeConversionKind::Convert) {
    const auto attributes=value_ir::operationAttributes(
        value_ir::ConvertOp(conversion.spec->target,conversion.spec->attributes));
    if(!attributes.empty())operation+=' '+attributes;
  }
  return equivalence::constantValue(source.type,source.literal,
      operation+'('+source.type+" -> "+target_type+')',target_type);
}
// Immutable, exact facts for fixed scalar launch parameters and coordinates.
// No memory loads, tensor values, branch overrides or algebraic guesses enter
// this cache. Each encountered typed value/edge is evaluated at most once per
// instance; this is not a traversal of every thread in the graph.
class ScalarSpecialization final {
 public:
  using Value=value_ir::Value;
  using Constant=equivalence::ConstantValue;
  // `lift_block_index`: the scalar-fold lowering's instance in lifting mode
  // (unit_lifting.h) knows no BlockIndex literal, apart from an enabled class-invariant axis
  // (InvariantBlockAxes); every other instance does.
  explicit ScalarSpecialization(const value_ir::Graph& graph,bool lift_block_index=false)
      :g_(graph),lift_block_index_(lift_block_index) {}
  // A class member's view of the representative's graph (class mode): a BlockIndex reads
  // `block_index` (the instance's CTA coordinates, the axis), the coordinate of the member's CTA of
  // the same rank, or nothing (nullopt: not a fact). Its reads note no unit site.
  using BlockIndexMap=std::function<std::optional<std::uint64_t>(
      const std::optional<std::array<std::uint64_t,3>>& cta,unsigned axis)>;
  ScalarSpecialization(const value_ir::Graph& graph,BlockIndexMap block_index)
      :g_(graph),block_index_(std::move(block_index)),defer_block_sites_(true) {}
  // The BlockIndex axes (bit 1<<axis) read since clearBlockAxes: each literal read, and each
  // cached fact's axes when it is used. A caller clears it before a query and reads it after to
  // learn on which CTA coordinates the answer depends. O(1).
  [[nodiscard]] std::uint8_t blockAxes() const noexcept {return block_axes_;}
  void clearBlockAxes() noexcept {block_axes_=0;}
  // The caller decides what a BlockIndex read means (blockAxes): no unit site is noted. O(1).
  void deferBlockSites() noexcept {defer_block_sites_=true;}
  // Operand nesting one known() or selected() query follows before it gives up.
  static constexpr unsigned kQueryDepth=128;
  std::optional<Constant> known(Value value,unsigned depth=0) {
    if(depth>=kQueryDepth){++truncated_evaluations_;return {};}
    value=g_.canonicalInterpretation(value);
    if(value.threadSelector()) {
      // Resolve the exact requested member before reading operands or caching
      // a fact. A selector may itself be a selected value (nested shuffle).
      // Never cache that annotated query under the unselected node key.
      const auto resolved=selected(value,depth+1);
      if(resolved.threadSelector())return {};
      return known(resolved,depth+1);
    }
    const auto& type=g_.type(value);
    if(!type.isScalar() || !type.element().isBitLike() || type.element().isParameterized() ||
       type.element().width()>64 || value.pointer() || value.threadSelector() || !value.indices().empty())return {};
    const Key key{value.nodeId(),value.instanceIndex(),value.resultIndex(),value.conversion().get()};
    if(auto it=cache_.find(key);it!=cache_.end()) {
      block_axes_|=it->second.axes;
      return it->second.constant;
    }
    const auto truncated_before=truncated_evaluations_;
    // The axes this fact reads (its own, apart from the query around it).
    const auto outer_axes=block_axes_;block_axes_=0;
    auto result=inspect(value,depth);
    const auto axes=block_axes_;block_axes_=std::uint8_t(outer_axes|axes);
    // Budget exhaustion is not an immutable fact about this value. A later
    // root query has a fresh depth budget and may prove the same expression.
    // Intrinsic unknowns remain cached; only context-dependent failure and
    // its ancestors are excluded. No additional recursive work is permitted.
    if(result || truncated_before==truncated_evaluations_)
      cache_.emplace(key,Entry{value,result,axes});
    return result;
  }
  Value selected(Value value,unsigned depth=0,bool preserve_data_select=false) {
    // This returns an existing selected operand, never builds/remerges nodes.
    // `result` read with the component indices and pointer view of `value`.
    const auto reselect=[&](Value result) {
      if(!value.indices().empty())result=g_.component(result,{value.indices().begin(),value.indices().end()});
      if(value.pointer())result=g_.asPointer(result,*value.pointer());
      return result;
    };
    for(;depth<kQueryDepth;++depth) {
      value=g_.canonicalInterpretation(value);
      if(value.threadSelector()) {
        const auto thread=known(*value.threadSelector(),depth+1);
        if(!thread)break;
        std::uint64_t member;
        try {member=std::stoull(thread->literal);}catch(const std::exception&) {break;}
        if(value.conversion()) {
          const auto c=*value.conversion();
          auto source=selected(g_.fromThread(c.source,*value.threadSelector()),depth+1,preserve_data_select);
          if(source.threadSelector())break;
          value=reselect(c.spec->kind==value_ir::TypeConversionKind::Bitcast
              ?g_.bitcast(source,c.spec->target):g_.convert(source,c.spec->target,c.spec->attributes));
          continue;
        }
        const auto& node=g_.definingNode(value);
        const auto at=node.memberIndex(member);
        if(!at)break;
        auto result=node.result(value.resultIndex(),*at);
        // A ThreadForward instance is that source thread's own value.
        if(dynamic_cast<const value_ir::ThreadForwardOp*>(&node.operation())) {
          if(!value.indices().empty() || value.pointer())break;
          value=g_.forwarded(result);continue;
        }
        value=reselect(result);continue;
      }
      // A WarpMma collective has one numerical matrix and many provenance
      // members. Only a stored, non-rebinding operand pattern certifies this;
      // ordinary per-thread operations and different collectives stay distinct.
      const auto& node=g_.definingNode(value);
      if(!value.conversion() && !value.pointer() && value.instanceIndex() &&
         dynamic_cast<const value_ir::WarpMmaOp*>(&node.operation())) {
        auto [entry,added]=collective_.try_emplace(node.id(),false);
        if(added && node.hasUniformThreadTemplate()) {
          node.forEachInstancePattern([&,entry=entry](const auto&,std::size_t begin,std::size_t count,bool rebind) {
            entry->second=!begin && count==node.instanceCount() && !rebind;
          });
        }
        if(entry->second) {
          auto result=node.result(value.resultIndex());
          if(!value.indices().empty())result=g_.component(result,{value.indices().begin(),value.indices().end()});
          value=result;
        }
      }
      if(preserve_data_select || value.conversion() || value.pointer() || !value.indices().empty() ||
         !dynamic_cast<const value_ir::SelectOp*>(&g_.definingNode(value).operation()))break;
      const auto operands=g_.instanceOperands(value);
      auto condition=known(operands[0],depth+1);
      if(!condition || condition->type!="pred" || (condition->literal!="0" && condition->literal!="1"))break;
      value=operands[condition->literal=="1"?1:2];
    }
    if(depth>=kQueryDepth)++truncated_evaluations_;
    return value;
  }
 private:
  using Key=std::tuple<std::size_t,std::size_t,std::size_t,const value_ir::TypeConversion*>;
  // `axes`: the BlockIndex axes the fact read (directly or through cached facts).
  struct Entry {Value retained;std::optional<Constant> constant;std::uint8_t axes=0;};
  const value_ir::Graph& g_;
  bool lift_block_index_=false;
  BlockIndexMap block_index_;
  bool defer_block_sites_=false;
  std::uint8_t block_axes_=0;
  std::map<Key,Entry> cache_;
  std::size_t truncated_evaluations_=0;
  std::map<std::size_t,bool> collective_;
  std::optional<Constant> inspect(Value value,unsigned depth) {
    const auto type=g_.type(value).element().toString();
    if(value.conversion()) {
      const auto& conversion=*value.conversion();
      auto source=known(conversion.source,depth+1);if(!source)return {};
      return constantThroughConversion(*source,conversion,type);
    }
    const auto& node=g_.definingNode(value);const auto& op=node.operation();
    std::optional<std::string> literal;
    if(const auto* parameter=dynamic_cast<const value_ir::InputParameterOp*>(&op))literal=parameter->specializedLiteral();
    else if(const auto* constant=dynamic_cast<const value_ir::ConstantOp*>(&op))literal=constant->literal();
    else if(const auto* coordinate_op=dynamic_cast<const value_ir::CoordinateOp*>(&op)) {
      const bool block=coordinate_op->kind()==value_ir::CoordinateKind::BlockIndex;
      // On an enabled class-invariant axis (InvariantBlockAxes) every member reads this literal:
      // noted as such, and read in lifting mode too.
      const bool invariant=block && !defer_block_sites_ &&
          NoteBlockRead(lift_block_index_?UnitSite::FoldSpecialization:UnitSite::ValueSpecialization,
                        static_cast<unsigned>(coordinate_op->axis()));
      if(block && lift_block_index_ && !invariant)return {};
      if(block)block_axes_|=std::uint8_t(1u<<static_cast<unsigned>(coordinate_op->axis()));
      if(block && block_index_) {
        const auto coordinate=block_index_(g_.instanceOrigin(value).cta_coordinates,
            static_cast<unsigned>(coordinate_op->axis()));
        if(!coordinate)return {};
        literal=std::to_string(*coordinate);
      } else if(auto coordinate=g_.instanceOrigin(value).coordinate_value)literal=std::to_string(*coordinate);
    }
    if(literal) {
      if(type=="pred") {
        if(*literal=="true" || *literal=="1")return Constant{"pred","1"};
        if(*literal=="false" || *literal=="0")return Constant{"pred","0"};
        return {};
      }
      return equivalence::constantValue(type,*literal);
    }
    if(dynamic_cast<const value_ir::SelectOp*>(&op)) {
      auto choice=selected(value,depth+1);
      return choice==value?std::nullopt:known(choice,depth+1);
    }
    if(!dynamic_cast<const value_ir::BinaryOp*>(&op) && !dynamic_cast<const value_ir::CompareOp*>(&op))return {};
    std::vector<Constant> operands;
    for(auto operand:g_.instanceOperands(value)) {
      auto constant=known(operand,depth+1);if(!constant)return {};
      operands.push_back(std::move(*constant));
    }
    std::ostringstream attr;op.printAttributes(attr);
    return equivalence::constantOperation(std::string(op.name()),type,attr.str(),operands);
  }
};
} // namespace sentryward::value_analysis
