#pragma once

#include "sentryward/algorithm/base/strong_id.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <vector>

namespace sentryward::algorithm {

// Kahn's algorithm over the vertices 0 .. indegree.size() - 1. `for_each_successor(v, release)`
// must call `release(w)` once for every edge v -> w. Both helpers consume `indegree`.

// The topological order that always takes the smallest ready event id next, so the order is
// deterministic (it reaches counterexample schedules). nullopt when the graph has a cycle.
template <class Count, class ForEachSuccessor>
std::optional<std::vector<EventId>> MinIdTopologicalOrder(std::vector<Count>& indegree,
                                                          ForEachSuccessor&& for_each_successor) {
  auto greater_id = [](EventId left, EventId right) { return left.value() > right.value(); };
  std::priority_queue<EventId, std::vector<EventId>, decltype(greater_id)> ready(greater_id);
  for (std::size_t index = 0; index < indegree.size(); ++index) {
    if (indegree[index] == 0) ready.push(EventId(static_cast<std::uint32_t>(index)));
  }
  std::vector<EventId> order;
  order.reserve(indegree.size());
  const auto release = [&](EventId successor) {
    if (--indegree[successor.value()] == 0) ready.push(successor);
  };
  while (!ready.empty()) {
    const EventId current = ready.top();
    ready.pop();
    order.push_back(current);
    for_each_successor(current, release);
  }
  if (order.size() != indegree.size()) return std::nullopt;
  return order;
}

// Whether the graph is acyclic. Only the number of visited vertices is observable, so the
// frontier is a stack.
template <class Count, class ForEachSuccessor>
bool IsAcyclicKahn(std::vector<Count>& indegree, ForEachSuccessor&& for_each_successor) {
  std::vector<std::uint32_t> ready;
  for (std::size_t index = 0; index < indegree.size(); ++index) {
    if (indegree[index] == 0) ready.push_back(static_cast<std::uint32_t>(index));
  }
  std::size_t visited = 0;
  const auto release = [&](std::uint32_t successor) {
    if (--indegree[successor] == 0) ready.push_back(successor);
  };
  while (!ready.empty()) {
    const auto current = ready.back();
    ready.pop_back();
    ++visited;
    for_each_successor(current, release);
  }
  return visited == indegree.size();
}

}  // namespace sentryward::algorithm
