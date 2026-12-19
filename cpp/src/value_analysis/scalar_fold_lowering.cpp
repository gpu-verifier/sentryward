#include "scalar_fold_lowering_impl.hpp"

namespace sentryward::value_analysis {
ScalarFoldResult lowerScalarFold(const value_ir::Graph& graph,const MemoryEliminationResult& memory,
                                const ScalarFoldOptions& options){
  return ScalarFoldLowering(graph,memory,options).run();
}
scalar_fold::BranchConditions lowerBranchConditions(const value_ir::Graph& graph,const MemoryEliminationResult& memory,
    const ScalarFoldOptions& options,const std::vector<BranchConditionRequest>& requests,std::size_t max_instances,
    double seconds,std::size_t max_nodes){
  // Its own graph, never collected while the conditions are built (every handle stays valid), and bounded:
  // conditions over `max_nodes` nodes (a predicate over a large computation) are not lowered (the set is
  // unavailable).
  auto own=options;
  own.collection_interval=0;
  own.construction_collection_interval=0;
  own.compared_outputs=nullptr;
  own.max_nodes=max_nodes;
  own.unbounded_nodes=false;
  own.deadline=std::chrono::steady_clock::now()+std::chrono::microseconds(std::int64_t(seconds*1e6));
  return ScalarFoldLowering(graph,memory,own).runConditions(requests,max_instances);
}
} // namespace sentryward::value_analysis
