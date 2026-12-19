#pragma once
#include "scalar_fold_lowering_impl.hpp"

namespace sentryward::value_analysis {
namespace {

// A collector root of `value`: its node and owner only. The collectors (RealExpressionBuilder,
// ReductionBuilder and Graph::collect) read a root's node and owner, check its conversion fields
// (made here, with Graph::validateRef's exception) and remap only its node and owner; the use
// strings stay in `value` and are not copied for every output and cache entry at each collection.
inline s::Ref collectorRoot(const s::Ref& value) {
  if(value.conversion.empty()!=value.converted_type.empty())
    throw std::invalid_argument("scalar-fold reference has incomplete conversion");
  return s::Ref{value.node,{},{},value.owner,{}};
}
// The remapped node and owner of a collector root, back into the value it was made from.
inline void restoreRoot(s::Ref& value,const s::Ref& root) {value.node=root.node;value.owner=root.owner;}

// Pacing of the next collections after one (automatic policy, unbounded nodes: every analysis run).
// scheduleCollection's step is min(max_nodes/4, ...), so a lowering whose live graph after a
// collection is L collects every max_nodes/4 new nodes at O(L) each. Here the step is
// max(max_nodes/4, L/2): collections geometrically spaced in the live graph, amortized O(1)
// collection work per new node, and at most 1.5 L + max_nodes/4 nodes between collections. The
// node ceiling (the size at which a projection collects under node pressure and retries its task)
// is raised to the next planned collection, so the pressure path does not fire before it. A
// collection never changes a value; only the collection counters and the representation of cached
// projections may differ. Explicit collection intervals (component tests) and bounded runs keep
// scheduleCollection's step.
// The next collection size `next` after a collection that left `live` nodes: at least live plus
// max(max_nodes/4, live/2). O(1).
inline void paceCollection(std::size_t& next,std::size_t live,const ScalarFoldOptions& options) {
  if(!options.unbounded_nodes || options.construction_collection_interval!=std::numeric_limits<std::size_t>::max())return;
  next=std::max(next,live+std::max<std::size_t>(std::max<std::size_t>(1,options.max_nodes/4),live/2));
}

// A collection of the lowering's graph (RealExpressionBuilder::collect with these roots, extendable
// roots and weak cache observers) that also carries the merges' forms (ScalarFoldLowering::merge_forms) to the new
// epoch: their nodes are observed as further weak nodes (never roots), and each surviving node's
// forms move to its new ID (MergeForms::remap). Without kept forms it is that collection alone.
// O(observed nodes) besides the collection; the collection itself is unchanged.
inline std::size_t collectKeepingForms(RealExpressionBuilder& builder,const s::Graph& graph,s::MergeForms& forms,
    std::span<s::Ref> roots,std::span<const s::Ref> extendable,std::span<std::optional<s::Id>> weak={}) {
  const auto kept=forms.observed(graph);
  if(!kept)return builder.collect(roots,extendable,weak);
  std::vector<std::optional<s::Id>> observed;observed.reserve(weak.size()+kept);
  observed.insert(observed.end(),weak.begin(),weak.end());
  for(s::Id id=0;id<kept;++id)observed.emplace_back(id);
  const auto removed=builder.collect(roots,extendable,observed);
  std::copy(observed.begin(),observed.begin()+std::ptrdiff_t(weak.size()),weak.begin());
  forms.remap(graph,std::span<const std::optional<s::Id>>(observed).subspan(weak.size()));
  return removed;
}

inline auto ScalarFoldLowering::collectFrontier(const std::vector<Projection>& work,const ProjectionKey& root) -> void {
  const ScopedAssign scope(collecting);
  collecting=true;
  // Completed projections are memoized computations, including results
  // whose *first* reuse is in a later output. Keep the existing cache while
  // it fits within graph headroom; a hit-only policy loses those results
  // before their first reuse. At pressure retain only actual dependencies.
  // Nothing below adds nodes before this decision takes effect.
  // Headroom: below the retention size (retainNodes(): the pressure point, max_nodes less a quarter,
  // or the larger retained_projection_nodes). Retention does not change when the collection runs.
  const bool headroom=result.graph.size()<retainNodes();
  // With headroom every cache entry is a root, so none is evicted whatever
  // the dependency set holds: build it only under pressure.
  KeySet needed;
  if(!headroom) {
    needed.insert(root);
    for(const auto& task:work)needed.insert(task.dependencies);
    for(const auto& [key,progress]:reduction_progress) {
      (void)key;
      needed.insert(progress.accumulator_key);
      needed.insert(progress.pending);
    }
  }
  std::vector<s::Ref> roots;
  for(const auto& output:result.outputs)roots.push_back(collectorRoot(output.value));
  // Dense marks over this epoch's IDs: the membership answers of a node set,
  // without a heap node and rehash per live node.
  // 1: live and traced; 2: live, its operands still to mark. Node IDs are topological, so
  // a descending sweep traces every pending descendant, reading live nodes in storage order.
  std::vector<char> live(result.graph.size());std::size_t live_count=0;
  const auto isLive=[&](s::Id id){return id<live.size() && live[id];};
  std::vector<s::Id> pending;
  for(const auto& value:roots)pending.push_back(value.node);
  const auto trace=[&] {
    for(const auto id:pending){result.graph.node(id);if(!live[id])live[id]=2;}  // an invalid ID throws here
    pending.clear();
    const auto& nodes=result.graph.nodes();
    for(s::Id id=live.size();id-->0;)if(live[id]==2) {
      live[id]=1;++live_count;
      for(const auto& child:nodes[id].operands)if(!live[child.node])live[child.node]=2;
    }
  };
  trace();
  needed.forEachId([&](std::uint32_t id) {  // empty under headroom
    if(const auto* value=keys.findId(id))pending.push_back(value->node);
  });
  if(headroom) {
    for(std::size_t i=0;i<keys.size();++i)pending.push_back(keys.valueAt(i).node);
  }
  trace();
  // A planned collection with headroom (automatic policy, unbounded nodes: every analysis run)
  // keeps every cached projection, so it can drop only the nodes that no output and no cache entry
  // reaches: at most graph - live_count of them (its roots are these and more: selection contexts,
  // pinned results, the reduction matcher's live entries). When that is below 1/32 of the graph,
  // the collection would renumber and reindex the whole graph and reset the reduction builder's
  // template tables to reclaim almost nothing (a lowering whose live graph is its cached
  // projections). It is skipped, and the next one planned as after a collection that kept the graph. Exact in values:
  // a collection chooses which nodes survive, never a value; the dead nodes (under 1/32 of the
  // graph, more only by the growth to the next planned collection) stay until a collection that
  // runs, so node IDs and the collection counters can differ. O(graph) for the trace instead of
  // the O(graph) rebuild. Under pressure, with explicit intervals or bounded nodes it collects.
  if(headroom && options.unbounded_nodes &&
     options.construction_collection_interval==std::numeric_limits<std::size_t>::max() &&
     result.graph.size()-live_count<result.graph.size()/32) {
    scheduleCollection();
    paceCollection(next_collection,result.graph.size(),options);
    node_ceiling=std::max(node_ceiling,next_collection);
    return;
  }
  keys.retainIf([&](std::uint32_t id,const s::Ref& value) {
    if(isLive(value.node) || needed.contains(id))return true;
    return false;
  });
  // Copy, not move: collect() first refreshes real-expression facts, and
  // that budget poll may raise a Failure the spatial-family loop recovers.
  // Nothing adds or erases a memo entry below, so positions stay valid.
  roots.reserve(roots.size()+keys.size());
  for(std::size_t i=0;i<keys.size();++i)roots.push_back(collectorRoot(keys.valueAt(i)));
  // Pending requests keep their selection contexts: the literals are roots and are remapped,
  // as are the partial results held across a projection (PinnedRoot).
  for(const auto& [serial,context]:select_contexts)
    for(const auto& literal:context.literals)roots.push_back(literal.first);
  roots.insert(roots.end(),pinned_roots.begin(),pinned_roots.end());
  result.nodes_reclaimed+=collectKeepingForms(real_expressions,result.graph,merge_forms,roots,
      std::span<const s::Ref>(roots).subspan(result.outputs.size(),keys.size()));
  ++result.construction_collections;
  for(std::size_t i=0;i<result.outputs.size();++i)restoreRoot(result.outputs[i].value,roots[i]);
  for(std::size_t i=0;i<keys.size();++i)restoreRoot(keys.valueAt(i),roots[result.outputs.size()+i]);
  auto remapped=roots.begin()+std::ptrdiff_t(result.outputs.size()+keys.size());
  // The same iteration order as above: nothing inserted or erased a context since.
  select_context_ids.clear();
  for(auto& [serial,context]:select_contexts) {
    for(auto& literal:context.literals)literal.first=std::move(*remapped++);
    select_context_ids.emplace(selectContextText(context.literals),serial);
  }
  for(auto& pinned:pinned_roots)pinned=std::move(*remapped++);
  if(result.graph.size()>options.max_nodes && !options.unbounded_nodes)
    fail("expression_node_limit_exceeded","scalar graph node limit exceeded");
  scheduleCollection();
  paceCollection(next_collection,result.graph.size(),options);
  node_ceiling=std::max(node_ceiling,next_collection);
}

// Observe, never root, cached projections. Consolidation must be allowed to
// discard concrete terms replaced by a Fold. Both collections remap only
// survivors, in O(cache entries) extra work; no ancestry search per entry.
inline auto ScalarFoldLowering::observedCache() -> std::vector<std::optional<s::Id>> {
  std::vector<std::optional<s::Id>> weak_cache;
  weak_cache.reserve(keys.size());
  // The nodes of the matcher-state keys: an entry whose node is unmarked has no matching state
  // (equal Refs have equal nodes), so only marked nodes take the Ref lookups. O(graph + matcher
  // entries) once instead of three hashed Ref lookups per cache entry; the same answers.
  std::vector<char> matching;
  reductions.markMatchingStateNodes(matching);
  for(std::size_t i=0;i<keys.size();++i) {
    const auto& value=keys.valueAt(i);
    result.graph.node(value); // validate owner before retaining only the ID
    // The following collect deliberately drops completed Fold matcher seeds.
    // Do not cache an accumulator whose compact extension needs those seeds.
    if(matching[value.node] && reductions.hasMatchingState(value))weak_cache.emplace_back(std::nullopt);
    else weak_cache.emplace_back(value.node);
  }
  return weak_cache;
}

// The cache entries whose observed nodes survived (observedCache, then collections), remapped;
// the others are dropped. Returns how many were dropped.
inline auto ScalarFoldLowering::retainObserved(const std::vector<std::optional<s::Id>>& weak_cache) -> std::size_t {
  std::size_t i=0,discarded=0;
  // No memo entry was added or erased since the observers were collected,
  // so the stable compaction visits them in the same order.
  keys.retainIf([&](std::uint32_t id,s::Ref& value) {
    const auto& weak=weak_cache[i++];
    if(weak) {
      const auto retained=result.graph.ref(*weak);
      value.node=retained.node;value.owner=retained.owner;
      return true;
    }
    (void)id;++discarded;
    return false;
  });
  return discarded;
}

// Phase f in lifting mode: with outputs pending and the graph at the pressure point (where a
// completed-output collection would run), the construction's unreachable nodes are collected
// before the pending outputs are lifted, which adds the members' bodies to the graph and its
// node budget (liftBudget). The roots and observed cache entries of a completed-output
// collection; no consolidation (phase f's own follows the lifting). O(graph).
inline auto ScalarFoldLowering::collectBeforeFinalLifting() -> void {
  if(!options.unit_lifting || instantiated_end>=result.outputs.size() || result.graph.size()<pressureNodes())return;
  if(!pinned_roots.empty())throw std::logic_error("a partial result is pinned across an output collection");
  auto weak_cache=observedCache();
  std::vector<s::Ref> live;live.reserve(result.outputs.size());
  for(const auto& out:result.outputs)live.push_back(collectorRoot(out.value));
  result.nodes_reclaimed+=real_expressions.collect(live, {}, weak_cache);
  for(std::size_t i=0;i<live.size();++i)restoreRoot(result.outputs[i].value,live[i]);
  // No request is pending between outputs (as in collectCompletedOutputs).
  select_contexts.clear();
  select_context_ids.clear();
  retainObserved(weak_cache);
  ++result.construction_collections;
}

// The number of nodes the outputs reach: what a collection rooted at the outputs alone keeps
// (collectCompletedOutputs). One descending sweep over dense marks (node IDs are topological).
// O(graph + reached edges), no allocation besides the marks.
inline auto ScalarFoldLowering::pendingLiveNodes() const -> std::size_t {
  const auto& nodes=result.graph.nodes();
  std::vector<char> live(nodes.size());
  for(const auto& out:result.outputs){result.graph.node(out.value);live[out.value.node]=1;}  // validates the owner
  std::size_t count=0;
  for(s::Id id=live.size();id-->0;)if(live[id]) {
    ++count;
    for(const auto& child:nodes[id].operands)live[child.node]=1;
  }
  return count;
}

inline auto ScalarFoldLowering::collectCompletedOutputs(bool force) -> void {
  if(!force && result.graph.size()<next_completed_collection)return;
  // Output compaction uses weak observers and would undo construction
  // cache retention. In the automatic policy it is a pressure operation,
  // not an operation at every newly completed family. Explicit intervals
  // continue to exercise aggressive moving collection in component tests.
  if(!force && options.construction_collection_interval==std::numeric_limits<std::size_t>::max() &&
      result.graph.size()<pressureNodes())return;
  // Only collectFrontier remaps pinned partial results (PinnedRoot).
  if(!pinned_roots.empty())throw std::logic_error("a partial result is pinned across an output collection");
  auto weak_cache=observedCache();
  // Below the retention size (retainNodes()) the observed cache entries are also roots of the
  // collections here, so a cached projection that later outputs request again survives; the
  // collections run at the same points and keep the same outputs, so the outputs' representation is
  // the same. An entry observedCache drops (an accumulator whose extension needs matcher seeds) is not
  // rooted. A collection never changes a value. O(cache entries) more roots.
  const bool retain=result.graph.size()<retainNodes();
  const auto collectOutputs=[&](std::vector<s::Ref>& roots) {
    const auto outputs=roots.size();
    if(retain)for(const auto& id:weak_cache)if(id)roots.push_back(collectorRoot(result.graph.ref(*id)));
    const auto removed=collectKeepingForms(real_expressions,result.graph,merge_forms,roots,{},weak_cache);
    roots.resize(outputs);
    return removed;
  };
  // Lifting mode, a collection under node pressure (not forced): pending outputs are neither
  // lifted nor consolidated; only the construction's unreachable nodes are collected. Lifting
  // replaces a representative's output bodies by its members' bodies, so the projections cached
  // in them (observed, never rooted) would be dropped and rebuilt by every later output that
  // shares them; consolidation takes instantiated outputs. Pending outputs are lifted, and then
  // consolidated, by a forced collection and at the end of the lowering (phase f), as in a
  // lowering that never reaches the pressure point. Exact: lifting and consolidation choose
  // representations, never values.
  const bool deferred=options.unit_lifting && !force && instantiated_end<result.outputs.size();
  // Lifting: consolidation takes instantiated outputs, so instantiate them first. The
  // instantiation adds the members' bodies (or member families) to the graph and its node
  // budget (liftBudget), so the construction's unreachable nodes are collected before it, as
  // the collection below would: the same roots and observed cache entries. O(graph), lifting
  // only, when outputs are pending.
  if(!deferred && options.unit_lifting && instantiated_end<result.outputs.size()) {
    std::vector<s::Ref> live;live.reserve(result.outputs.size());
    for(const auto& out:result.outputs)live.push_back(collectorRoot(out.value));
    result.nodes_reclaimed+=collectOutputs(live);
    for(std::size_t i=0;i<live.size();++i)restoreRoot(result.outputs[i].value,live[i]);
  }
  if(!deferred)instantiatePending();
  std::vector<s::Ref> roots;roots.reserve(result.outputs.size());
  // Lifting mode, deferred: when the pending outputs alone still hold half of the pressure point,
  // the lowering would run into the node budget before they are lifted: the next output's
  // construction can need as much again. They are then merged among themselves, per unit, as a
  // per-unit lowering's consolidation merges its completed outputs (mergeRepresentativeFamilies, pending),
  // and the bodies the merged families replace are collected. They stay pending (parametric);
  // lifting takes the merged families. Exact: a merge chooses a representation, never a value.
  // Only a lowering whose pending outputs hold that much after a collection takes this path.
  //
  // In every analysis run (automatic policy, unbounded nodes) the graph is collected once around
  // such a merge, after it, instead of before and after it. A collection before the merge would keep
  // exactly the nodes the pending outputs reach (its roots are the outputs; the matcher's entries
  // are not extendable here and weak cache entries retain nothing), so their count, taken by one
  // descending sweep over dense marks (pendingLiveNodes), decides the merge as that collection's
  // size would. The merge then runs on the uncollected graph: it reads its outputs' bodies, which
  // are the same nodes (hash-consing keeps one node per structure, and a collection keeps every
  // node an output reaches), and it decides by structure, never by node ID (canonical term order,
  // shifted-body comparison, (allocation, offset) order), so it merges the same families into the
  // same bodies. A node it builds may be one the skipped collection would have dropped and the
  // merge then rebuilt; it is the same structure. The one collection after it keeps what the
  // second of two collections would keep: the nodes the merged outputs reach, and the cache entries
  // and carried forms whose nodes survive (a cache entry on such a node survives with it: the same
  // memoized value). Node IDs and the collection counters can differ. This saves one whole-graph
  // rebuild per merge: O(graph) for the sweep instead of the O(graph) rebuild. Explicit intervals
  // (component tests) and bounded runs keep both collections, so their node budget sees the
  // collected graph.
  // Only above the retention size (!retain). Below it the retention rule above (collectOutputs) roots
  // every observed cache entry in these collections, so the collection before the merge keeps more than
  // the outputs' nodes and its size, not pendingLiveNodes(), decides the merge as that rule has it; both
  // collections then run (the reused-entry roots below are a subset of the retained ones there).
  const bool once=deferred && !retain && options.unbounded_nodes &&
      options.construction_collection_interval==std::numeric_limits<std::size_t>::max();
  //
  // Reused projections are kept across such a collection. In lifting mode the pending outputs'
  // bodies, and after a merge their merged families, do not reach the projections later outputs
  // read again (such as the loop-carried state of a chunked recurrence, which every output row of
  // the chunk reads): observed only weakly, those entries would be dropped at every collection and
  // rebuilt by the next outputs, each rebuild projecting the state's whole chain of earlier chunks
  // again. So the collection here also roots every cache entry hit since the
  // previous completed-output collection (ProjectionKeys::markReused) whose observer is set (an
  // accumulator with matching state stays dropped, observedCache); the marks are then cleared, so
  // an entry not read again for a whole interval is dropped at the next one. Exact: a cache entry
  // is a memoized projection, a function of its key; keeping it changes which nodes survive and
  // what is recomputed, never a value. The merge decision still counts the outputs' nodes alone.
  // O(cache entries) for the marks; memory: the reused entries' nodes stay until an interval
  // that does not read them.
  std::vector<s::Ref> reused;
  if(once)for(std::size_t i=0;i<keys.size();++i)
    if(keys.reusedAt(i) && weak_cache[i])reused.push_back(collectorRoot(keys.valueAt(i)));
  // The collection itself is collectOutputs(roots), which below the retention size also roots the
  // observed cache entries.
  const auto collectPending=[&] {
    roots.clear();
    for(const auto& out:result.outputs)roots.push_back(collectorRoot(out.value));
    roots.insert(roots.end(),reused.begin(),reused.end());
    result.nodes_reclaimed+=collectOutputs(roots);
    for(std::size_t i=0;i<result.outputs.size();++i)restoreRoot(result.outputs[i].value,roots[i]);
    reused.clear();  // remapped through their observers; collected at most once more as plain outputs
  };
  const auto live=once?pendingLiveNodes():std::size_t{0};
  if(!once || live<pressureNodes()/2)collectPending();
  lift_discarded=0; // abandoned member copies (instantiateClasses) are collected
  const auto peak=result.peak_construction_nodes;
  if(deferred && (once?live:result.graph.size())>=pressureNodes()/2) {
    if(mergeRepresentativeFamilies(nullptr,true)) {
      ++result.pending_output_merges;
      // The merge builds its generalized and shifted bodies beside the ones they replace, as a
      // consolidation does on its artifact graph, so the graph may stand above the node budget until
      // this collection drops the replaced bodies; the budget is the collected graph's (the next
      // construction checks it). The builder's own budget poll is therefore off for this collection.
      // peak_construction_nodes stays the construction's peak, as with a consolidation.
      const ScopedAssign scope(collecting);
      collecting=true;
      collectPending();
      result.peak_construction_nodes=std::max(peak,result.graph.size());
    } else if(once) {
      // No family merged: the collection the merge was decided on, after the attempt (whose
      // canonical bodies the outputs now hold, as after the attempt in the two-collection order).
      collectPending();
      result.peak_construction_nodes=std::max(peak,result.graph.size());
    }
  }
  if(!deferred && !output_domains.empty()) {
    // Typed bf16 reads only, and no two-dimensional families (mergeRepresentativeFamilies).
    canonicalizeOutputs(familyOutputs(),CanonicalForms::Bf16Fields);
    s::Artifact artifact;artifact.graph=std::move(result.graph);
    for(std::size_t i=0;i<result.outputs.size();++i) {
      const auto& output=result.outputs[i];
      if(auto domain=output_domains.find(i);domain!=output_domains.end()) {
        artifact.output_families.push_back(domain->second.family(output));
      } else artifact.outputs.push_back({output.region.allocation,output.region.offset,output.region.bytes,output.value});
    }
    const auto before=artifact.graph.size();
    result.output_families_merged+=s::consolidateOutputs(artifact,{},weak_cache,real_expressions.summaryObserver());
    if(before>artifact.graph.size())result.nodes_reclaimed+=before-artifact.graph.size();
    result.graph=std::move(artifact.graph);result.outputs.clear();output_domains.clear();
    for(const auto& output:artifact.outputs)
      result.outputs.push_back({{output.allocation,output.offset,output.bytes},output.value});
    for(const auto& family:artifact.output_families) {
      OutputDomain domain(family.shape,family.strides_bytes);
      if(!family.element_bytes || domain.count>UINT64_MAX/family.element_bytes)
        fail("scalar_fold_prerequisite","collected output payload overflow");
      const auto bytes=domain.count*family.element_bytes;
      output_domains.emplace(result.outputs.size(),std::move(domain));
      result.outputs.push_back({{family.allocation,family.offset,bytes},family.body});
    }
    // Lifting: every rebuilt output was instantiated before the consolidation;
    // outputs completed from here on start at the new end.
    instantiated_end=result.outputs.size();
  }
  // No request is pending between outputs: retire the selection contexts, whose literals this
  // collection did not keep. Their serials stay unused (next_select_context).
  select_contexts.clear();
  select_context_ids.clear();
  retainObserved(weak_cache);
  keys.clearReused();
  ++result.construction_collections;
  scheduleCollection();
  paceCollection(next_collection,result.graph.size(),options);
  node_ceiling=std::max(node_ceiling,next_collection);
  const auto cap=std::max<std::size_t>(1,options.max_nodes/4);
  const auto growth=std::min(cap,std::max(options.construction_collection_interval,result.graph.size()/2));
  next_completed_collection=std::max(result.graph.size()+growth,
      std::min(std::max<std::size_t>(1,options.max_nodes/2),next_completed_collection+growth));
  paceCollection(next_completed_collection,result.graph.size(),options);
}

} // namespace
} // namespace sentryward::value_analysis
