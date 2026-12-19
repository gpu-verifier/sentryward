#pragma once
#include "scalar_fold_lowering_impl.hpp"

namespace sentryward::value_analysis {
namespace {

// Decided branch conditions (lowerBranchConditions). This ScalarFoldLowering holds no outputs:
// its graph is the conditions' own. Construction and completed-output collections are off for it
// (lowerBranchConditions), so every handle below stays valid until the graph is moved out.
//
// 1. Instances: a request names one observed visit of one template (its predicate value and the thread
//    group that reached it). Every thread of the group made the visit; its predicate is the node's
//    instance of that thread (memberIndex). A thread without an instance fails the set.
// 2. Projection: each instance is projected as an output is (project), with the same reads, memory
//    elimination and fixed inputs; in lifting mode BlockIndex stays a unit parameter.
// 3. Lifting (class mode): the representative's instance is instantiated for its own unit and for every
//    member of its class (instantiate, as instantiateClassesOnce copies an output body): unit parameters
//    become the member's coordinates and representative-absolute cells move by the member's δ. A member
//    with a per-iteration δ, a missing δ, or any refusal of the instantiation fails the set.
// 4. Site counters: a numeric or declined BlockIndex read made while projecting baked or lost the
//    representative's coordinate: the set fails. The counters are restored to their values before the
//    projection either way, so the driver's lifting decisions do not see this lowering.
// Cost: O(instances x condition cone) nodes for the representatives (the projection memo shares their
// common parts), plus O(members x instantiated cone) in class mode; at most options.max_nodes nodes (else the
// set is unavailable). Entries: one per distinct (condition, decided value).
inline auto ScalarFoldLowering::runConditions(const std::vector<BranchConditionRequest>& requests,std::size_t max_instances)
    -> s::BranchConditions {
  s::BranchConditions out;
  out.observations=requests.size();
  auto& sites=UnitSiteCounters();
  const auto before=UnitSiteCounts();
  std::array<std::uint64_t,kUnitSiteCount> moved{};
  bool restored=false;
  const auto restore=[&] {
    if(restored)return;
    restored=true;
    for(std::size_t k=0;k<kUnitSiteCount;++k) {
      const auto now=sites[k].load(std::memory_order_relaxed);
      moved[k]=now>before[k]?now-before[k]:0;
      if(moved[k])sites[k].fetch_sub(moved[k],std::memory_order_relaxed);
    }
  };
  struct Instance {std::size_t request;std::uint64_t thread;CtaCoordinates cta;s::Ref value;};
  std::vector<Instance> instances;
  try {
    std::set<std::tuple<std::uint64_t,std::uint64_t,std::uint64_t,std::uint64_t>> seen; // (line, cta, thread, visit)
    std::uint64_t estimate=0;  // estimated nodes of every instance (the cost guard below)
    for(std::size_t r=0;r<requests.size();++r) {
      const auto& request=requests[r];
      const auto& p=request.predicate;
      if(!p.isBare())
        fail("branch_condition_unsupported","a decided predicate is no bare scalar value");
      const auto& node=input.definingNode(p);
      const auto& group=input.group(request.group);
      const auto& type=input.type(p);
      if(!type.isScalar())fail("branch_condition_unsupported","a decided predicate is no scalar");
      // Cost guard: the first instance's projection (the request's other instances share its template, and the
      // projection memo its common parts) adds at most 4096 nodes, and that size times the request's threads
      // (times its class's units in class mode) stays within 4x the node budget: a predicate over a large
      // computation (a vote over a softmax row) is not lowered.
      std::uint64_t units=1;
      if(options.unit_lifting)
        if(const auto at=input.instanceOrigin(p).cta_coordinates)
          if(const auto found=options.unit_lifting->members.find(unitOrigin(*at));found!=options.unit_lifting->members.end())
            units+=found->second.size();
      for(std::size_t k=0;k<group.threads.size();++k) {
        const auto thread=group.threads[k];
        const auto member=node.memberIndex(thread);
        if(!member)fail("branch_condition_instance_missing","a thread of the reaching group has no predicate instance");
        const auto value=node.result(p.resultIndex(),*member);
        const auto origin=input.instanceOrigin(value);
        if(!origin.cta || !origin.cta_coordinates || origin.thread!=thread)
          fail("branch_condition_unsupported","a predicate instance is not the thread's");
        if(!seen.emplace(request.line,*origin.cta,thread,request.visit).second)continue;
        if(instances.size()>=max_instances)fail("branch_condition_instance_limit","too many decided branch visits");
        if(options.deadline && std::chrono::steady_clock::now()>*options.deadline)
          fail("scalar_fold_time_limit","the decided branch conditions exceed their time allowance");
        output_cta.value=origin.cta_coordinates;output_cta.writer=origin.cta_coordinates;
        const auto before_nodes=result.graph.size();
        instances.push_back({r,thread,*origin.cta_coordinates,project(value,Offset{},type.element())});
        ++out.representative_instances;
        if(k==0) {
          const auto cone=std::uint64_t(result.graph.size()-before_nodes);
          estimate+=cone*group.threads.size()*units;
          if(cone>4096 || estimate>4*std::uint64_t(options.max_nodes))
            fail("branch_condition_cone_limit","a decided predicate depends on a large computation");
        }
      }
    }
    restore();
    // A BlockIndex read the projection made numerically, or declined, bakes in or loses the
    // representative's coordinate: its members' conditions would not be lifted exactly.
    for(std::size_t k=0;k<kUnitSiteCount;++k)
      if(moved[k] && k!=std::size_t(UnitSite::InvariantRead) && options.unit_lifting)
        fail("branch_condition_unit_site","a decided predicate reads its block coordinate numerically");
    // One entry per distinct (condition value, decided predicate value): visits whose conditions are the same
    // hash-consed expression (e.g. every thread of a CTA testing one per-row flag) are one check. The first
    // visit's provenance is kept; `out.duplicate_visits` counts the others.
    std::set<std::tuple<s::Id,std::string,std::string,std::string,bool>> distinct;
    const auto entry=[&](const Instance& i,const s::Ref& value,bool member,const CtaCoordinates& cta) {
      const auto& request=requests[i.request];
      if(!distinct.emplace(value.node,value.conversion,value.converted_type,value.pointer_provenance,request.required).second) {
        ++out.duplicate_visits;
        return;
      }
      s::BranchCondition c;
      c.line=request.line;c.thread=i.thread;c.visit=request.visit;c.decision=request.decision;
      c.cta=cta;c.required=request.required;c.member=member;c.value=value;
      out.entries.push_back(std::move(c));
    };
    if(!options.unit_lifting) {
      for(const auto& i:instances)entry(i,i.value,false,i.cta);
    } else {
      const auto& lifting=*options.unit_lifting;
      const auto kappa=instantiationMarks(false),moving=instantiationMarks(true);
      std::map<CtaCoordinates,std::unordered_map<s::Id,s::Ref>> own,copies;
      std::uint64_t members=0;
      for(const auto& i:instances) {
        const auto rep=unitOrigin(i.cta);
        auto body=i.value;
        if(kappa.at(body.node))body=instantiate(body,{rep,nullptr,nullptr},kappa,own[rep]);
        entry(i,body,false,i.cta);
        const auto found=lifting.members.find(rep);
        if(found==lifting.members.end())continue;
        for(const auto& member:found->second) {
          if(!member.pieces.empty())fail("branch_condition_piecewise_member","a member with a per-iteration offset");
          if(options.deadline && (members&255)==0 && std::chrono::steady_clock::now()>*options.deadline)
            fail("scalar_fold_time_limit","the decided branch conditions exceed their time allowance");
          if(++members>max_instances)fail("branch_condition_instance_limit","too many decided branch visits");
          const UnitInstance unit{member.origin,&member.delta,&member.ctas,nullptr};
          CtaCoordinates cta{};
          for(unsigned axis=0;axis<3;++axis)cta[axis]=member.origin[axis]+(i.cta[axis]-rep[axis]);
          entry(i,instantiate(i.value,unit,moving,copies[member.origin]),true,cta);
          if(result.graph.size()>options.max_nodes)
            fail("expression_node_limit_exceeded","decided branch conditions exceed their node budget");
        }
      }
      out.member_instances=members;
    }
  } catch(const Failure& e) {
    out.unavailable=e.code+": "+e.what();
  } catch(const IndexedSourceLimit& e) {
    out.unavailable=std::string("branch_condition_limit: ")+e.what();
  } catch(const value_ir::LayoutError& e) {
    out.unavailable=std::string("branch_condition_layout: ")+e.what();
  } catch(const std::exception& e) {
    out.unavailable=std::string("branch_condition_error: ")+e.what();
  }
  restore();
  if(!out.unavailable.empty())out.entries.clear();
  out.graph=std::move(result.graph);
  return out;
}

} // namespace
} // namespace sentryward::value_analysis
