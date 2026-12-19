#pragma once
#include "egraph_engine.hpp"

namespace sentryward::equivalence {
namespace {

inline auto Engine::result(Status status, std::string reason) const -> Result {
  auto stats = statistics_;
  stats.nodes = nodes_.size();
  return {status, std::move(reason), stats};
}

inline auto Engine::physicalWorkPlan(const std::vector<Key>& snapshot,
    std::size_t floor,std::size_t already_spent,bool account_global_work) -> PhysicalWorkPlan {
  namespace w=epoch_work_allowance;
  PhysicalWorkPlan out;w::PhysicalEpoch size;
  if(already_spent>w::maximum_work) {
    out.initial=w::maximum_work;out.remaining=0;out.exhausted=true;return out;
  }
  for(const auto& k:snapshot) {
    poll();constexpr std::size_t cost=6; // Header/edges/four scalar lengths.
    if(cost>w::maximum_work-already_spent-out.sizing) {
      out.initial=w::maximum_work;out.remaining=out.initial-already_spent-out.sizing;
      out.physical=size.allowance(floor).physical;out.exhausted=true;return out;
    }
    if(account_global_work && options_.max_work) {
      if(work_>options_.max_work || cost>options_.max_work-work_)throw BudgetExhausted{"work_budget"};
      work_+=cost;
    }
    out.sizing+=cost; // Precharge before actual scalar header inspection.
    const std::array<std::size_t,4> lengths{
        k.type.size(),k.name.size(),k.attributes.size(),k.provenance.size()};
    size.addHeader(k.children.size(),lengths);
  }
  const auto allowance=size.allowance(floor);out.initial=allowance.max_work;out.physical=allowance.physical;
  if(already_spent>out.initial || out.sizing>out.initial-already_spent) {
    out.remaining=0;out.exhausted=true;return out;
  }
  out.remaining=out.initial-already_spent-out.sizing;return out;
}

} // namespace
} // namespace sentryward::equivalence
