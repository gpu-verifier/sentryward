#pragma once
#include "egraph_engine.hpp"

namespace sentryward::equivalence {
namespace {

inline auto Engine::BoundedProducts::admitted(Use use) -> bool {
  use.body=registry.heads.owner(use.body);
  if(use.scope>=registry.scopes.size() || use.body>=registry.heads.snapshot.size() ||
      !registry.heads.charge())return false;
  const auto& k=registry.heads.snapshot[use.body];
  if(!realType(k.type) || !k.provenance.empty() || !registry.heads.engine.finite_[use.body])return false;
  const auto& free=registry.heads.engine.free_indices_[use.body];
  if(free.size()>8 || !registry.heads.charge(free.size()+1))return false;
  for(auto level:free)if(level>=registry.scopes[use.scope].domains.size())return false;
  return true;
}

inline auto Engine::BoundedProducts::factors(std::span<const Use> uses,bool strict_real_products) -> std::optional<std::vector<Use>> {
  if(uses.empty() || uses.size()>8 || !registry.heads.charge(uses.size()))return {};
  struct Task {Use use;bool ready=false;};std::vector<Task> tasks;
  for(auto use:uses)tasks.push_back({use});
  std::unordered_set<Class> active;std::vector<Use> result;std::size_t steps=0;
  while(!tasks.empty()) {
    if(++steps>48 || !registry.heads.charge())return {};
    auto task=tasks.back();tasks.pop_back();task.use.body=registry.heads.owner(task.use.body);
    if(task.ready){active.erase(task.use.body);continue;}
    if(active.contains(task.use.body) || !admitted(task.use))return {};
    auto head=registry.heads.compact(task.use.body);if(!head)return {};
    const auto& k=registry.heads.snapshot[*head];
    if(k.type!=registry.heads.snapshot[task.use.body].type || !k.provenance.empty())return {};
    if(k.kind==KeyKind::Operation && k.name=="Multiply") {
      // Numeric projection's marker is an admitted ideal
      // arithmetic head, not an unknown modifier. Other modifiers remain
      // opaque/Unknown; leaf encodings are compared by the full mapper.
      if(!arithmetic(k) || k.children.size()!=2 || (strict_real_products && k.type!="real"))return {};
      active.insert(task.use.body);tasks.push_back({task.use,true});
      tasks.push_back({{k.children[0],task.use.scope}});tasks.push_back({{k.children[1],task.use.scope}});
    } else {
      // Exact ideal unit identity. No rounded coefficient, SAT or
      // arbitrary conversion is discarded; unknown constants stay factors.
      if(k.kind==KeyKind::Constant && k.name=="1" && k.attributes.empty())continue;
      if(result.size()==8)return {};result.push_back(task.use);
    }
  }
  return result;
}

inline auto Engine::BoundedProducts::group(std::span<const Use> input,bool strict_real_products) -> std::optional<Groups> {
  auto normalized=factors(input,strict_real_products);if(!normalized || !registry.heads.charge(2))return {};
  Groups result;result.factor_count=normalized->size();
  for(auto use:*normalized) {
    auto tag=registry.heads.shallow(use.body);if(!tag)return {};
    std::size_t i=0;
    for(;i<result.size;++i) {
      if(!registry.heads.charge())return {};
      if(result.data[i].tag==*tag)break;
    }
    if(i<result.size) {
      if(result.data[i].use!=use || !registry.heads.charge())return {};
      ++result.data[i].copies;
    } else {
      if(result.size==result.data.size() || !registry.heads.charge(4))return {};
      result.data[result.size++]={*tag,use,1};
    }
  }
  if(!registry.heads.charge(4*result.size))return {}; // Active-only optional return copy.
  return result;
}

inline auto Engine::BoundedProducts::pairedFactors(Use reference,Use actual) -> std::optional<std::vector<FactorPair>> {
  // SAME selected <=8-factor factory and multiplicity-preserving matching,
  // exposed as actual Uses, not a relation proof or fabricated Context.
  // Physical Engine properties may not admit an adapter-owned namespace.
  if(registry.heads.adapter)return {};
  // This ideal-real paired route may not reassociate a raw rounded
  // f32/f64 product nested beneath an explicit real parent. Keep the SAME
  // selected factor parser; other callers keep their own policy.
  auto r=group(std::span(&reference,1),true),a=group(std::span(&actual,1),true);
  if(!r || !a || !registry.heads.charge(4*r->size+1))return {};
  std::vector<FactorPair> result;result.reserve(r->size);
  if(!pairGroups(*r,*a,[&](Use p,Use q){result.emplace_back(p,q);return true;}))return {};
  return result;
}

} // namespace
} // namespace sentryward::equivalence
