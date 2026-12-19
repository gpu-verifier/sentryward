#include "sentryward/algorithm/diagnostics/performance_profile.h"
#include "sentryward/algorithm/analysis/happens_before_graph.h"
#include "sentryward/algorithm/event_ir/template_schedule.h"
#include "sentryward/algorithm/base/dynamic_bitset.h"
#include "sentryward/algorithm/base/topological_order.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace sentryward::algorithm {

namespace {

HappensBeforeEdgeReason toHappensBeforeReason(EventEdgeReason reason) {
  switch (reason) {
    case EventEdgeReason::kSourceProgramOrder:
      return HappensBeforeEdgeReason::kSourceProgramOrder;
    case EventEdgeReason::kSourceCompletionDependency:
      return HappensBeforeEdgeReason::kSourceCompletionDependency;
    case EventEdgeReason::kInternalIssueToDone:
      return HappensBeforeEdgeReason::kInternalIssueToDone;
    case EventEdgeReason::kStateDefUse:
      return HappensBeforeEdgeReason::kStateDefUse;
    case EventEdgeReason::kCollectiveArrival:
      return HappensBeforeEdgeReason::kCollectiveArrival;
    case EventEdgeReason::kCollectiveRelease:
      return HappensBeforeEdgeReason::kCollectiveRelease;
    case EventEdgeReason::kAsyncEffectDependency:
      return HappensBeforeEdgeReason::kAsyncEffectDependency;
    case EventEdgeReason::kAsyncAggregate:
      return HappensBeforeEdgeReason::kAsyncAggregate;
    case EventEdgeReason::kAwaitRequirement:
      return HappensBeforeEdgeReason::kAwaitRequirement;
    case EventEdgeReason::kEndpointDependency:
      return HappensBeforeEdgeReason::kEndpointDependency;
  }
  throw std::logic_error("unhandled event edge reason");
}

EventEdgeReason toTopologyReason(HappensBeforeEdgeReason reason) {
  switch (reason) {
    case HappensBeforeEdgeReason::kSourceProgramOrder:
      return EventEdgeReason::kSourceProgramOrder;
    case HappensBeforeEdgeReason::kSourceCompletionDependency:
      return EventEdgeReason::kSourceCompletionDependency;
    case HappensBeforeEdgeReason::kInternalIssueToDone:
      return EventEdgeReason::kInternalIssueToDone;
    case HappensBeforeEdgeReason::kStateDefUse:
      return EventEdgeReason::kStateDefUse;
    case HappensBeforeEdgeReason::kCollectiveArrival:
      return EventEdgeReason::kCollectiveArrival;
    case HappensBeforeEdgeReason::kCollectiveRelease:
      return EventEdgeReason::kCollectiveRelease;
    case HappensBeforeEdgeReason::kAsyncEffectDependency:
      return EventEdgeReason::kAsyncEffectDependency;
    case HappensBeforeEdgeReason::kAsyncAggregate:
      return EventEdgeReason::kAsyncAggregate;
    case HappensBeforeEdgeReason::kAwaitRequirement:
      return EventEdgeReason::kAwaitRequirement;
    case HappensBeforeEdgeReason::kEndpointDependency:
      return EventEdgeReason::kEndpointDependency;
    case HappensBeforeEdgeReason::kCertifiedPreviousPhase:
    case HappensBeforeEdgeReason::kCertifiedPhaseCompletion:
    case HappensBeforeEdgeReason::kWaitRelease:
      return EventEdgeReason::kInternalIssueToDone;
  }
  throw std::logic_error("unhandled happens-before edge reason");
}

bool isDerivedReason(HappensBeforeEdgeReason reason) {
  return reason == HappensBeforeEdgeReason::kCertifiedPreviousPhase ||
         reason == HappensBeforeEdgeReason::kCertifiedPhaseCompletion ||
         reason == HappensBeforeEdgeReason::kWaitRelease;
}

HappensBeforeGraphMutationError mutationError(
    HappensBeforeGraphMutationErrorCode code,
    std::optional<EventId> from = std::nullopt,
    std::optional<EventId> to = std::nullopt,
    std::optional<PhaseKey> phase = std::nullopt) {
  return HappensBeforeGraphMutationError{code, from, to, phase};
}

// Keep unique source rows shared. Only rows with parallel edges need an owned
// deduplicated representation; their first-occurrence order is unchanged.
void DeduplicateAdjacency(AdjacencyOverlay& rows, std::size_t index,
                          DynamicBitset& seen) {
  const auto input = rows.at(index);
  if (input.size() < 2) return;
  bool duplicate = false;
  for (EventId neighbor : input) {
    const auto neighbor_index = indexOf(neighbor);
    duplicate |= seen.test(neighbor_index);
    seen.set(neighbor_index);
  }
  for (EventId neighbor : input) seen.reset(indexOf(neighbor));
  if (!duplicate) return;

  std::vector<EventId> output;
  output.reserve(input.size());
  for (EventId neighbor : input) {
    const auto index = indexOf(neighbor);
    if (!seen.test(index)) {
      seen.set(index);
      output.push_back(neighbor);
    }
  }
  for (EventId neighbor : output) {
    seen.reset(indexOf(neighbor));
  }
  rows.replace(index, std::move(output));
}

}  // namespace

std::size_t HappensBeforeGraph::eventCount() const noexcept {
  return events_.size();
}

std::size_t HappensBeforeGraph::edgeCount() const noexcept {
  return edges_.size();
}

std::size_t HappensBeforeGraph::version() const noexcept { return version_; }

bool HappensBeforeGraph::contains(EventId id) const noexcept {
  return indexOf(id) < events_.size();
}

Event HappensBeforeGraph::event(EventId id) const {
  return events_.at(indexOf(id));
}

const EventRecords& HappensBeforeGraph::events() const noexcept {
  return events_;
}

const HappensBeforeEdges& HappensBeforeGraph::edges() const noexcept {
  return edges_;
}

std::shared_ptr<const EventRelations> HappensBeforeGraph::relationStorage() const {
  std::lock_guard lock(*relation_mutex_);
  if(!relation_snapshot_) {
    if(base_relations_)relation_snapshot_=std::make_shared<const EventRelations>(base_relations_,eventCount(),edges_);
    else relation_snapshot_=std::make_shared<const EventRelations>(events_,edges_);
  }
  return relation_snapshot_;
}

EventNeighbors HappensBeforeGraph::predecessors(EventId id) const {
  return predecessors_.at(indexOf(id));
}

EventNeighbors HappensBeforeGraph::successors(EventId id) const {
  return successors_.at(indexOf(id));
}

std::optional<EventId> HappensBeforeGraph::phaseCompletion(
    PhaseKey phase) const {
  const auto found = phase_completions_.find(phase);
  if (found == phase_completions_.end()) {
    return std::nullopt;
  }
  return found->second;
}

const DerivedEdgeJustifications& HappensBeforeGraph::justifications()
    const noexcept {
  return justifications_;
}

std::optional<EventOrder> HappensBeforeGraph::topologicalOrder()
    const {
  if(forward_ordered_)return EventOrder::identity(eventCount());
  if (MostlyTemplateCompressed(events_))
    return TemplateTopologicalOrder(events_, edges_,relationStorage());
  std::vector<std::size_t> indegree(events_.size());
  for (std::size_t index = 0; index < events_.size(); ++index) {
    indegree[index] = predecessors_[index].size();
  }
  auto order = MinIdTopologicalOrder(indegree, [&](EventId current, auto&& release) {
    for (EventId successor : successors_[indexOf(current)]) release(successor);
  });
  if (!order) return std::nullopt;
  return std::move(*order);
}

bool HappensBeforeGraph::isAcyclic() const {
  if (acyclic_cache_ && acyclic_cache_->first == version_)
    return acyclic_cache_->second;
  if (MostlyTemplateCompressed(events_)) {
    const bool acyclic = TemplateTopologicalOrder(events_, edges_,relationStorage()).has_value();
    acyclic_cache_ = std::pair{version_, acyclic};
    return acyclic;
  }
  std::vector<std::size_t> pending(events_.size());
  for (std::size_t index = 0; index < events_.size(); ++index) {
    pending[index] = predecessors_[index].size();
  }
  const bool acyclic = IsAcyclicKahn(pending, [&](std::uint32_t current, auto&& release) {
    for (EventId successor : successors_[current]) release(successor.value());
  });
  acyclic_cache_ = std::pair{version_, acyclic};
  return acyclic;
}

const EventDag& HappensBeforeGraph::graph() const {
  if (!topology_snapshot_version_.has_value() ||
      *topology_snapshot_version_ != version_) {
    rebuildSnapshot();
  }
  return topology_snapshot_;
}

void HappensBeforeGraph::invalidateSnapshot() noexcept {
  std::lock_guard lock(*relation_mutex_);
  relation_snapshot_.reset();
  topology_snapshot_version_.reset();
  acyclic_cache_.reset();
}

void HappensBeforeGraph::rebuildSnapshot() const {
  EventDagBuilder builder(events_);

  std::set<std::pair<EventId, EventId>> adjacency;
  for (const HappensBeforeEdge& edge : edges_) {
    if (!adjacency.emplace(edge.from, edge.to).second) {
      continue;
    }
    if (!builder.addEdge(edge.from, edge.to, toTopologyReason(edge.reason),
                         edge.source_edge)) {
      throw std::logic_error(
          "happens-before graph edge references a missing event");
    }
  }
  topology_snapshot_ = std::move(builder).freeze();
  topology_snapshot_version_ = version_;
}

HappensBeforeGraphBuilder::HappensBeforeGraphBuilder(
    const LoweredProgram& program, const ReferenceTrace* trace)
    : HappensBeforeGraphBuilder(program.graph(), program.actors(), trace) {}

HappensBeforeGraphBuilder::HappensBeforeGraphBuilder(
    const EventDag& base, std::vector<ActorInfo> actors, const ReferenceTrace* trace) {
  if (!base.isAcyclic()) {
    throw std::invalid_argument("lowered program graph is cyclic");
  }
  if (trace) happens_before_graph_.trace_order_.emplace(
      ProfileCall("sync.validate_trace_order", [&] { return TraceOrder(base, *trace); }));
  Initialize(base, std::move(actors), trace != nullptr,
             trace ? trace->effectPhases().size() : 0, trace ? trace->waitTargets().size() : 0);
}

HappensBeforeGraphBuilder::HappensBeforeGraphBuilder(
    const EventDag& base, std::vector<ActorInfo> actors, TraceOrder validated_order,
    const ReferenceTrace& trace) {
  if (!base.isAcyclic()) {
    throw std::invalid_argument("lowered program graph is cyclic");
  }
  if (validated_order.baseCount() != base.eventCount())
    throw std::invalid_argument("validated trace order covers other events");
  validated_order.dropCompletions();
  happens_before_graph_.trace_order_.emplace(std::move(validated_order));
  Initialize(base, std::move(actors), true, trace.effectPhases().size(), trace.waitTargets().size());
}

void HappensBeforeGraphBuilder::Initialize(const EventDag& base, std::vector<ActorInfo> actors,
    bool traced, std::size_t effect_phases, std::size_t wait_targets) {
  happens_before_graph_.actors_ = std::move(actors);
  const auto completions = traced ? happens_before_graph_.trace_order_->completionCount() : 0;
  happens_before_graph_.events_=base.events();
  happens_before_graph_.base_relations_=base.adjacencyStorage()?base.adjacencyStorage()->relationStorage():nullptr;
  happens_before_graph_.events_.reserve(base.events().storedBindingCount() + completions);
  happens_before_graph_.predecessors_ = AdjacencyOverlay(
      base.adjacencyStorage(), AdjacencyOverlay::Direction::kPredecessors,
      base.eventCount() + completions);
  happens_before_graph_.successors_ = AdjacencyOverlay(
      base.adjacencyStorage(), AdjacencyOverlay::Direction::kSuccessors,
      base.eventCount() + completions);
  base.events().forEachAffineColumn([&](const Event& event, const auto& delta,
      std::size_t begin, std::size_t stride, std::size_t count) {
    if (indexOf(event.id) != begin || (count > 1 && delta[0] != std::int64_t(stride))) {
      throw std::invalid_argument("lowered program event IDs are not dense");
    }
    if (std::holds_alternative<MBarrierPhaseCompleteEvent>(event.payload)) {
      throw std::invalid_argument(
          "lowered program contains a derived phase-completion event");
    }
  });

  std::size_t derived_capacity = 0;
  const auto maximum = static_cast<std::size_t>(PTRDIFF_MAX);
  if (base.edgeCount() > maximum) throw std::length_error("HB edge count exceeds iterator limit");
  if (traced) {
    const auto effects = effect_phases;
    const auto waits = wait_targets;
    const auto available = maximum - base.edgeCount();
    if (effects > available / 2 || waits > available - 2 * effects)
      throw std::length_error("HB edge count exceeds iterator limit");
    derived_capacity = 2 * effects + waits;
  }
  happens_before_graph_.edges_.reserve(std::min(derived_capacity, base.edges().storedBindingCount()));
  base.edges().forEachAffineColumn([&](const EventEdge& edge, const auto& delta, auto, auto, std::size_t count) {
    happens_before_graph_.forward_ordered_ &= edge.from<edge.to;
    if (!base.contains(edge.from) || !base.contains(edge.to))
      throw std::invalid_argument("lowered program edge has an invalid ID");
    const auto last_from = std::int64_t(edge.from.value()) + delta[0] * std::int64_t(count - 1);
    const auto last_to = std::int64_t(edge.to.value()) + delta[1] * std::int64_t(count - 1);
    if (last_from < 0 || last_to < 0 || std::uint64_t(last_from) >= base.eventCount() ||
        std::uint64_t(last_to) >= base.eventCount()) throw std::invalid_argument("lowered program edge has an invalid ID");
    happens_before_graph_.forward_ordered_ &= last_from < last_to;
    HappensBeforeEdge copied{edge.from, edge.to, toHappensBeforeReason(edge.reason), edge.source_edge, std::nullopt};
    // A single edge joins the plain rows stored before it: appendAffine would open a template
    // segment of its own for it, larger than its row. The edge sequence and every column a reader
    // visits stay the same.
    if (count == 1) happens_before_graph_.edges_.push_back(std::move(copied));
    else happens_before_graph_.edges_.appendAffine(std::move(copied), delta, count);
  });
  if (const auto* relations = base.adjacencyStorage() ? base.adjacencyStorage()->relations() : nullptr) {
    const auto [sources, targets] = relations->potentialParallelFamilies();
    if (!sources.empty() || !targets.empty()) {
      DynamicBitset seen(base.eventCount());
      const auto deduplicate = [&](const auto& families, auto& adjacency) {
        for (auto family : families) {
          const auto& members = relations->layout()->families()[family];
          for (std::size_t i = 0; i < members.count; ++i)
            DeduplicateAdjacency(adjacency, members.first.value() + members.stride * i, seen);
        }
      };
      deduplicate(sources, happens_before_graph_.successors_);
      deduplicate(targets, happens_before_graph_.predecessors_);
    }
  } else {
    DynamicBitset seen(base.eventCount());
    for (const Event& event : base.events()) {
      DeduplicateAdjacency(happens_before_graph_.predecessors_, indexOf(event.id), seen);
      DeduplicateAdjacency(happens_before_graph_.successors_, indexOf(event.id), seen);
    }
  }
  happens_before_graph_.invalidateSnapshot();
  happens_before_graph_.acyclic_cache_ =
      std::pair{happens_before_graph_.version_, true};
}

const HappensBeforeGraph& HappensBeforeGraphBuilder::happensBeforeGraph()
    const noexcept {
  return happens_before_graph_;
}

bool HappensBeforeGraphBuilder::reaches(EventId from, EventId to) const {
  ProfileScope profile("builder.cycle_search");
  if (!happens_before_graph_.contains(from) ||
      !happens_before_graph_.contains(to)) {
    return false;
  }
  if (from == to) {
    return true;
  }

  std::vector<bool> visited(happens_before_graph_.eventCount(), false);
  std::vector<EventId> worklist{from};
  visited[indexOf(from)] = true;
  for (std::size_t cursor = 0; cursor < worklist.size(); ++cursor) {
    ++profile.nodes;
    for (EventId successor : happens_before_graph_.successors(worklist[cursor])) {
      ++profile.edges;
      if (successor == to) {
        return true;
      }
      const std::size_t index = indexOf(successor);
      if (!visited[index]) {
        visited[index] = true;
        worklist.push_back(successor);
      }
    }
  }
  return false;
}

Result<void, HappensBeforeGraphMutationError>
HappensBeforeGraphBuilder::addCertifiedEdge(EventId from, EventId to,
                                            HappensBeforeEdgeReason reason,
                                            CertificateRef certificate) {
  ProfileScope profile("builder.add_edge");
  if (frozen_) {
    return Fail(
        mutationError(HappensBeforeGraphMutationErrorCode::kFrozen, from, to,
                      certificate.phase));
  }
  if (!happens_before_graph_.contains(from) ||
      !happens_before_graph_.contains(to)) {
    return Fail(
        mutationError(HappensBeforeGraphMutationErrorCode::kMissingEvent, from,
                      to, certificate.phase));
  }
  if (!isDerivedReason(reason)) {
    return Fail(
        mutationError(HappensBeforeGraphMutationErrorCode::kInvalidReason, from,
                      to, certificate.phase));
  }
  const auto* order = happens_before_graph_.traceOrder();
  if (order && order->rank(from) >= order->rank(to)) {
    return Fail(
        mutationError(HappensBeforeGraphMutationErrorCode::kTraceOrderViolation,
                      from, to, certificate.phase));
  }
  if (!order && (from == to || (!hasAdjacency(from, to) && reaches(to, from)))) {
    return Fail(
        mutationError(HappensBeforeGraphMutationErrorCode::kCycle, from, to,
                      certificate.phase));
  }

  const HappensBeforeEdge edge{from, to, reason, std::nullopt, certificate};
  const auto key = std::tuple{from, to, reason, certificate.phase};
  if (certified_edges_.contains(key)) {
    return Result<void, HappensBeforeGraphMutationError>::Success();
  }

  if (!hasAdjacency(from, to)) {
    appendAdjacency(from, to);
  }
  happens_before_graph_.edges_.pushBackAffine(edge);
  happens_before_graph_.forward_ordered_ &= from<to;
  happens_before_graph_.justifications_.push_back(
      DerivedEdgeJustification{from, to, reason, certificate});
  certified_edges_.insert(key);
  ++happens_before_graph_.version_;
  happens_before_graph_.invalidateSnapshot();
  happens_before_graph_.acyclic_cache_ =
      std::pair{happens_before_graph_.version_, true};
  return Result<void, HappensBeforeGraphMutationError>::Success();
}

Result<void, HappensBeforeGraphMutationError>
HappensBeforeGraphBuilder::addCertifiedEdges(
    std::span<const std::pair<EventId, EventId>> edges,
    HappensBeforeEdgeReason reason, CertificateRef certificate) {
  ProfileScope profile("builder.add_edge_batch");
  const auto* order = happens_before_graph_.traceOrder();
  if (!order) {
    for (const auto& [from, to] : edges) {
      auto added = addCertifiedEdge(from, to, reason, certificate);
      if (!added) return added;
    }
    return Result<void, HappensBeforeGraphMutationError>::Success();
  }
  for (const auto& [from, to] : edges) {
    const auto fail = [&](HappensBeforeGraphMutationErrorCode code) {
      return Fail(
          mutationError(code, from, to, certificate.phase));
    };
    if (frozen_) return fail(HappensBeforeGraphMutationErrorCode::kFrozen);
    if (!happens_before_graph_.contains(from) || !happens_before_graph_.contains(to))
      return fail(HappensBeforeGraphMutationErrorCode::kMissingEvent);
    if (!isDerivedReason(reason)) return fail(HappensBeforeGraphMutationErrorCode::kInvalidReason);
    if (order->rank(from) >= order->rank(to))
      return fail(HappensBeforeGraphMutationErrorCode::kTraceOrderViolation);
  }
  DerivedEdgeJustifications additions;
  std::vector<std::pair<EventId, EventId>> fresh;
  fresh.reserve(edges.size());
  for (const auto& [from, to] : edges) {
    if (!certified_edges_.emplace(from, to, reason, certificate.phase).second) continue;
    if (!hasAdjacency(from, to)) appendAdjacency(from, to);
    happens_before_graph_.forward_ordered_ &= from < to;
    fresh.emplace_back(from, to);
  }
  if (fresh.empty()) return Result<void, HappensBeforeGraphMutationError>::Success();
  for (std::size_t begin = 0; begin < fresh.size();) {
    std::size_t end = begin + 1;
    DerivedEdgeCodec::Delta delta{};
    if (end < fresh.size()) {
      delta = {std::int64_t(fresh[end].first.value()) - fresh[begin].first.value(),
               std::int64_t(fresh[end].second.value()) - fresh[begin].second.value()};
      ++end;
      while (end < fresh.size() &&
          std::int64_t(fresh[end].first.value()) - fresh[end - 1].first.value() == delta[0] &&
          std::int64_t(fresh[end].second.value()) - fresh[end - 1].second.value() == delta[1]) ++end;
    }
    const DerivedEdgeJustification value{fresh[begin].first, fresh[begin].second, reason, certificate};
    additions.appendAffine(value, delta, end - begin);
    happens_before_graph_.justifications_.appendAffine(value, delta, end - begin);
    begin = end;
  }
  additions.forEachAffineColumn([&](const auto& edge,const auto& delta,auto,auto,std::size_t count) {
    happens_before_graph_.edges_.appendAffine(
        HappensBeforeEdge{edge.from,edge.to,edge.reason,std::nullopt,edge.certificate},
        HappensBeforeEdgeCodec::Delta{delta[0],delta[1],0,0},count);
  });
  profile.edges = fresh.size();
  ++happens_before_graph_.version_;
  happens_before_graph_.invalidateSnapshot();
  happens_before_graph_.acyclic_cache_ = std::pair{happens_before_graph_.version_, true};
  return Result<void, HappensBeforeGraphMutationError>::Success();
}

Result<EventId, HappensBeforeGraphMutationError>
HappensBeforeGraphBuilder::addPhaseCompletion(PhaseKey phase) {
  if (frozen_) {
    return Fail(
        mutationError(HappensBeforeGraphMutationErrorCode::kFrozen,
                      std::nullopt, std::nullopt, phase));
  }
  if (happens_before_graph_.phase_completions_.contains(phase)) {
    return Fail(
        mutationError(
            HappensBeforeGraphMutationErrorCode::kDuplicatePhaseCompletion,
            std::nullopt, std::nullopt, phase));
  }
  if (happens_before_graph_.events_.size() >
      static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    return Fail(
        mutationError(HappensBeforeGraphMutationErrorCode::kEventIdOverflow,
                      std::nullopt, std::nullopt, phase));
  }

  const EventId id(
      static_cast<std::uint32_t>(happens_before_graph_.events_.size()));
  if (happens_before_graph_.trace_order_ &&
      !happens_before_graph_.trace_order_->appendCompletion(id, phase)) {
    return Fail(
        mutationError(HappensBeforeGraphMutationErrorCode::kTraceOrderViolation,
                      std::nullopt, std::nullopt, phase));
  }
  happens_before_graph_.events_.push_back(Event{
      id, EventSchedulingClass::kUrgentDerived, std::nullopt, std::nullopt,
      MBarrierPhaseCompleteEvent{phase.barrier, phase.phase}});
  happens_before_graph_.predecessors_.emplace_back();
  happens_before_graph_.successors_.emplace_back();
  happens_before_graph_.phase_completions_.emplace(phase, id);
  ++happens_before_graph_.version_;
  happens_before_graph_.invalidateSnapshot();
  happens_before_graph_.acyclic_cache_ =
      std::pair{happens_before_graph_.version_, true};
  return id;
}

const HappensBeforeGraph& HappensBeforeGraphBuilder::freeze() noexcept {
  frozen_ = true;
  return happens_before_graph_;
}

bool HappensBeforeGraphBuilder::frozen() const noexcept { return frozen_; }

HappensBeforeGraph HappensBeforeGraphBuilder::takeFrozen() && {
  if(!frozen_) throw std::logic_error("proof graph must be frozen before transfer");
  return std::move(happens_before_graph_);
}

bool HappensBeforeGraphBuilder::hasAdjacency(EventId from, EventId to) const {
  const EventNeighbors successors =
      happens_before_graph_.successors(from);
  return std::find(successors.begin(), successors.end(), to) !=
         successors.end();
}

void HappensBeforeGraphBuilder::appendAdjacency(EventId from, EventId to) {
  happens_before_graph_.successors_.append(indexOf(from), to);
  happens_before_graph_.predecessors_.append(indexOf(to), from);
}

}  // namespace sentryward::algorithm
