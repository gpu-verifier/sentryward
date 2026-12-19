#pragma once
#include "sentryward/scalar_fold/artifact.h"
#include <memory>
namespace sentryward::scalar_fold {
// The optional merges of mergeOutputFamilies (all off by default).
struct MergeOptions {
  // Contiguous equal rows also become one two-dimensional family.
  bool tensor_families=false;
  // Without tensor_families: runs of at least 16 equal rows at any constant row stride, other
  // families interleaved, become one two-dimensional family (outputs at symbolic positions
  // excepted) when the rows lie in a regular tiling (every family between two of them is a row of
  // the same shape); every row is checked against the generalized body.
  bool strided_rows=false;
  // Runs of at least 16 one-element families at one constant stride larger than the element first
  // become one-dimensional strided families (every member checked against the generalized body);
  // the class-mode lowering asks for it for pending outputs under node pressure.
  bool strided_runs=false;
};
// Merge adjacent flat families with exactly shifted scalar/fold bodies (mergeOutputFamilies with
// `options`), then collect the graph.
// Weak cache node IDs observe the final collection without retaining obsolete
// scalar expansions when adjacent outputs become one indexed family.
// `observer` observes that final collection (Graph::collect).
std::size_t consolidateOutputs(Artifact&,MergeOptions options={},
                               std::span<std::optional<Id>> weak_nodes={},
                               const Graph::RemapObserver& observer={});
// The merge of consolidateOutputs on a family list, in (allocation, offset) order, without
// collecting the graph, plus the merges `options` enables. Returns the number of families merged
// away. O(graph) for the affine forms, then linear in the families plus the body pairs compared.
std::size_t mergeOutputFamilies(Graph&,std::vector<OutputFamily>&,MergeOptions options={});
// The affine forms mergeOutputFamilies computes over the whole graph, kept across merges of
// several family lists on one graph (one per unit, mergeRepresentativeFamilies) instead of being
// recomputed for each: they depend only on the immutable nodes, and only nodes made since the
// last merge are added. A collection (new graph epoch) recomputes them. Exact: the same forms.
class MergeForms {
 public:
  MergeForms();
  ~MergeForms();
  MergeForms(const MergeForms&)=delete;
  MergeForms& operator=(const MergeForms&)=delete;
  // Carrying the forms through a collection of their graph (Graph::collect keeps live order, and
  // its weak nodes report each observed node's new ID or that it was dropped). observed(graph): the
  // number of nodes whose forms are kept for graph's current epoch, which the collection observes as
  // weak nodes 0, 1, ...; forms of an earlier epoch are released and 0 is returned. remap(graph,
  // weak): after that collection, each surviving node's forms move to its new ID and the forms take
  // the new epoch. Exact: a node's forms and shape signature are functions of the node and its
  // descendants, never of IDs, so they are the values a fresh computation gives. O(observed nodes).
  std::size_t observed(const Graph& graph);
  void remap(const Graph& graph,std::span<const std::optional<Id>> weak);
  struct Impl;
 private:
  friend std::size_t mergeOutputFamilies(Graph&,std::vector<OutputFamily>&,MergeOptions,MergeForms&);
  std::unique_ptr<Impl> impl_;
};
std::size_t mergeOutputFamilies(Graph&,std::vector<OutputFamily>&,MergeOptions options,MergeForms&);
// Statistics of the merges above on the calling thread, cumulative since the thread started (a
// report takes the difference around one lowering): the operand edges and roots that the row
// merges' outer-binder shift kept in place because no Index or Fold lies at or below them (such a
// subtree is its own shifted image; it is neither visited nor rebuilt).
std::size_t outerBinderSharedOperands();
// Row-run partners of strided-row merges skipped without building their shifted copies, because a
// read-only check showed that their third row is not the generalization of the first two rows
// (such a run would end before kTensorMinRows rows and not be kept); per calling thread, cumulative.
std::size_t skippedRowPartners();
}
