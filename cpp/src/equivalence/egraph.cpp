#include "egraph_engine.hpp"

namespace sentryward::equivalence {
struct FrozenUpdateEgraph::Impl {
  FrozenIndex index;
};
FrozenUpdateEgraph::FrozenUpdateEgraph(const s::Graph& graph,std::span<const s::Ref> roots,
    Options options,std::span<const std::string> positives):impl_(std::make_unique<Impl>()) {
  Engine engine(options,positives);
  std::vector<Class> imported_roots;
  if(!options.max_nodes || !options.max_work || options.timeout.count()<=0 || roots.empty())return;
  try {
    imported_roots=engine.import(graph,roots);
    s::Graph other;auto sentinel=other.inputParameter(graph.type(roots[0]),"$update_never_equal");
    auto y=engine.import(other,std::span(&sentinel,1));
    // Full bounded saturation, not an equality query that could return early.
    std::vector<Class> unmatched(imported_roots.size(),y[0]);
    engine.saturate(imported_roots,unmatched);
  } catch(const BudgetExhausted&) {
  } catch(const std::invalid_argument&) {
  }
  // Even a budget stop retains only proven unions. Queries can miss, never
  // infer inequivalence or introduce a new union from an unproved candidate.
  impl_->index=engine.freeze(imported_roots);
}
FrozenUpdateEgraph::~FrozenUpdateEgraph()=default;
FrozenUpdateEgraph::FrozenUpdateEgraph(FrozenUpdateEgraph&&) noexcept=default;
FrozenUpdateEgraph& FrozenUpdateEgraph::operator=(FrozenUpdateEgraph&&) noexcept=default;
FrozenUpdateEgraph::Lookup FrozenUpdateEgraph::importedRoot(std::size_t index) const {
  if(index>=impl_->index.imported_roots.size())return {};
  return {impl_->index.imported_roots[index],1};
}

}  // namespace sentryward::equivalence
