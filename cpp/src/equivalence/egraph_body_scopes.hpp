#pragma once
#include "egraph_engine.hpp"

namespace sentryward::equivalence {
namespace {

inline auto Engine::BodyScopeRegistry::domain(const ScopeView& v,std::uint32_t level) const -> std::optional<std::pair<unsigned,std::uint64_t>> {
  if(!valid(v))return {};
  if(level<scopes[v.parent].domains.size())return std::pair{0u,std::uint64_t(scopes[v.parent].domains[level])};
  if(v.body_fold && level==scopes[v.parent].domains.size()) {
    // Distinct ORIGINAL Fold BODY occurrences never compare equal merely
    // by binder/count. This value token cannot alias a resident domain ID.
    return std::pair{1u,(std::uint64_t(v.parent)<<32)|*v.body_fold};
  }
  return {};
}

inline auto Engine::BodyScopeRegistry::sameAssignment(Class cls,const ScopeView& reference,const ScopeView& actual,
    std::span<const std::uint32_t> covered) -> bool {
  if(!valid(reference) || !valid(actual))return false;
  cls=heads.owner(cls);const auto& free=heads.engine.free_indices_[cls];
  if(free.size()>64 || !heads.charge(free.size()+1))return false;
  for(auto level:free) {
    if(std::find(covered.begin(),covered.end(),level)!=covered.end())continue;
    auto r=domain(reference,level),a=domain(actual,level);
    auto rc=count(reference,level),ac=count(actual,level);
    if(!r || !a || r!=a || !rc || rc!=ac)return false;
  }
  return true;
}

inline auto Engine::BodyScopeRegistry::output() -> std::optional<Id> {
  const auto& o=heads.engine.options_;
  if(o.outer_binders>max_depth || o.outer_index_extents.size()!=o.outer_binders ||
      !heads.charge(o.outer_binders+1))return {};
  if(!scopes.empty())return Id{0};
  auto root_bounds=bounds.root(o.outer_binders,o.outer_index_extents);if(!root_bounds)return {};
  Scope root{*root_bounds,{}};
  for(auto count:o.outer_index_extents) {
    if(!count)return {};root.domains.push_back(next_domain++);
  }
  identity_slots+=root.domains.size()+1;
  scopes.push_back(std::move(root));return Id{0};
}

inline auto Engine::BodyScopeRegistry::insideFold(Id parent,Class head) -> std::optional<Id> {
  if(parent>=scopes.size() || head>=heads.snapshot.size() || !heads.charge())return {};
  const auto& k=heads.snapshot[head];
  if(k.kind!=KeyKind::Fold || !k.fold ||
      k.children.size()!=2 || !k.fold->count ||
      !k.attributes.empty() || !k.provenance.empty())return {};
  const auto key=std::pair{parent,head};
  if(!heads.charge(1+std::bit_width(body_scopes.size()+1)))return {};
  if(auto found=body_scopes.find(key);found!=body_scopes.end())return found->second;
  auto nested=bind(parent,k.fold->binder_level,k.fold->count);if(!nested)return {};
  const auto id=static_cast<Id>(scopes.size());scopes.push_back(std::move(*nested));
  body_scopes.emplace(key,id);return id;
}

inline auto Engine::BodyScopeRegistry::bind(Id parent,std::uint32_t binder,std::uint64_t count) -> std::optional<Scope> {
  if(parent>=scopes.size() || !count || !retainedCapacity(scopes.size(),"occurrence_scope"))return {};
  const auto rank=bounds.rank(scopes[parent].bounds);
  if(!rank || *rank>max_depth)return {};
  if(identity_slots>max_identity_slots || *rank+2>max_identity_slots-identity_slots)return {};
  if(!heads.charge(*rank+1))return {};
  auto next=bounds.bindBody(scopes[parent].bounds,binder,count);if(!next)return {};
  // Only <=8 source identity fields are copied; count storage is Catalog's.
  Scope nested{*next,scopes[parent].domains,parent};nested.domains.push_back(next_domain++);
  identity_slots+=nested.domains.size()+1;return nested;
}

inline auto Engine::BodyScopeRegistry::boundedAffine(const IndexAffine& affine,Id scope) -> bool {
  if(scope>=scopes.size() || affine.coefficients.size()>64 ||
      !heads.charge(affine.coefficients.size()+1))return false;
  auto maximum=affine.constant;
  for(auto [level,coefficient]:affine.coefficients) {
    const auto extent=count(scope,level);if(!extent)return false;
    std::uint64_t term;
    if(__builtin_mul_overflow(coefficient,*extent-1,&term) ||
        __builtin_add_overflow(maximum,term,&maximum))return false;
  }
  return true;
}

inline auto Engine::BodyScopeRegistry::validate(const Context& c) -> bool {
  if(heads.adapter || c.reference_scope>=scopes.size() || c.actual_scope>=scopes.size() ||
      c.axis_count>c.axes.size() || !heads.charge(c.axis_count+1))return false;
  const auto& reference=scopes[c.reference_scope];const auto& actual=scopes[c.actual_scope];
  std::optional<std::uint32_t> previous_reference;
  for(unsigned i=0;i<c.axis_count;++i) {
    ++coordinate_checks;
    const auto& a=c.axes[i];
    if(a.reference_level>=reference.domains.size() || !a.extent ||
        (previous_reference && a.reference_level<=*previous_reference))return false;
    previous_reference=a.reference_level;
    if(a.actual_shift && !a.actual_level)return false;
    const auto extent=count(a.actual_shift?c.actual_scope:c.reference_scope,
        a.actual_shift?*a.actual_level:a.reference_level);
    if(!extent || a.offset>=*extent || a.extent>*extent-a.offset)return false;
    std::optional<IndexAffine> coordinate;
    if(a.point) {
      if(a.coordinate_image || a.actual_level || a.actual_shift || a.point->owner!=this || a.point->image>=images.size() ||
          !heads.charge())return false;
      const auto& p=*a.point;const auto& image=images[p.image];
      if(image.scope!=c.reference_scope || image.level!=a.reference_level ||
          p.actual_scope!=c.actual_scope || p.coordinate!=heads.owner(a.actual_coordinate) ||
          p.local>=image.end-image.begin)return false;
      coordinate.emplace();coordinate->constant=p.local;
    } else if(a.coordinate_image) {
      auto image=view(*a.coordinate_image);
      if(!image || !a.actual_level ||
          image->scope!=(a.actual_shift?c.reference_scope:c.actual_scope) ||
          image->level!=(a.actual_shift?a.reference_level:*a.actual_level) ||
          image->coordinate!=heads.owner(a.actual_coordinate))return false;
      // Borrow a checked one-term logical image; no graph node is created
      // and the original narrow BODY scope is never widened.
      coordinate.emplace();coordinate->constant=image->begin;
      coordinate->coefficients.emplace(image->level,1);
    } else coordinate=heads.affine(a.actual_coordinate);
    if(!coordinate || !boundedAffine(*coordinate,a.actual_shift?c.reference_scope:c.actual_scope) ||
        coordinate->constant!=a.offset)return false;
    if(a.actual_level) {
      // Both axes are already live in their ORIGINAL lexical scopes.
      // Their semantic roles may be permuted (e.g. finite Sum interchange),
      // but the assignment must remain injective. Scope BODY extension
      // still requires a fresh binder beyond every existing live axis.
      for(unsigned j=0;j<i;++j)
        if(c.axes[j].actual_level==a.actual_level)return false;
      if(*a.actual_level>=actual.domains.size() ||
          a.extent!=count(a.actual_shift?c.reference_scope:c.actual_scope,
              a.actual_shift?a.reference_level:*a.actual_level) ||
          coordinate->coefficients.size()!=1 ||
          !coordinate->coefficients.contains(a.actual_shift?a.reference_level:*a.actual_level) ||
          coordinate->coefficients.at(a.actual_shift?a.reference_level:*a.actual_level)!=1)return false;
    } else if(a.extent!=1 || !coordinate->coefficients.empty())return false;
  }
  return true;
}

// Both maps are small checked exact-u64 summaries from the shared factory.
// Reference/actual namespaces remain separate, even when axis labels match.
inline auto Engine::BodyScopeRegistry::projectLeaf(IndexAffine& reference,IndexAffine& actual,const Context& initial,
    unsigned active,Id reference_scope,Id actual_scope,
    std::span<const std::pair<std::uint32_t,std::uint32_t>> lexical) -> bool {
  ++affine_checks;
  if(!boundedAffine(reference,reference_scope) || !boundedAffine(actual,actual_scope) ||
      !heads.charge((lexical.size()+initial.axis_count+1)*
          (1+std::bit_width(reference.coefficients.size()+actual.coefficients.size()+1))))return false;
  for(unsigned i=0;i<initial.axis_count;++i)if(active&(1u<<i)) {
    const auto& a=initial.axes[i];
    const auto found=reference.coefficients.find(a.reference_level);
    const auto coefficient=found==reference.coefficients.end()?0:found->second;
    std::uint64_t shift;
    if(__builtin_mul_overflow(coefficient,a.offset,&shift))return false;
    auto& shifted=a.actual_shift?actual.constant:reference.constant;
    if(__builtin_add_overflow(shifted,shift,&shifted))return false;
    reference.coefficients.erase(a.reference_level);
    if(a.actual_level) {
      const auto sample=actual.coefficients.find(*a.actual_level);
      if(coefficient!=(sample==actual.coefficients.end()?0:sample->second))return false;
      actual.coefficients.erase(*a.actual_level);
    }
  }
  for(auto [a,b]:lexical) {
    const auto ca=reference.coefficients.contains(a)?reference.coefficients.at(a):0;
    const auto cb=actual.coefficients.contains(b)?actual.coefficients.at(b):0;
    if(ca!=cb)return false;reference.coefficients.erase(a);actual.coefficients.erase(b);
  }
  return true;
}

inline auto Engine::BodyScopeRegistry::finishLeaf(const IndexAffine& reference,const IndexAffine& actual,
    Id reference_scope,Id actual_scope) -> bool {
  if(reference.constant!=actual.constant || reference.coefficients!=actual.coefficients)return false;
  for(auto [level,coefficient]:reference.coefficients) {
    if(!heads.charge() || level>=scopes[reference_scope].domains.size() ||
        level>=scopes[actual_scope].domains.size() ||
        scopes[reference_scope].domains[level]!=scopes[actual_scope].domains[level] ||
        count(reference_scope,level)!=count(actual_scope,level))return false;
  }
  return true;
}

} // namespace
} // namespace sentryward::equivalence
