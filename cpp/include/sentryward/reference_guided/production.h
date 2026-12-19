#pragma once
// The production API: comparisons of a reference document with a scalar-fold artifact.
#include "sentryward/reference_guided/comparison.h"
#include "sentryward/reference_guided/document_spill.h"
#include <cstdint>
#include <functional>
#include <map>
#include "sentryward/scalar_fold/artifact.h"
#include "sentryward/support/spill_store.h"
namespace rg {
Document fromArtifact(const sentryward::scalar_fold::Artifact&);
// The decided branch conditions as the probe reads them (ConditionSet): their graph as a raw document,
// its nodes' free levels and the entries. O(nodes + operands + entries).
std::shared_ptr<const ConditionSet> conditionSet(const sentryward::scalar_fold::BranchConditions&);
void alignOutputs(Document& reference,Document& kernel,J& mapping);
// The bytes the mapping's outputs compare on the optimized side, per
// allocation; empty when the output mapping is malformed or names an
// allocation twice (the comparison refuses those itself).
std::map<std::string,sentryward::scalar_fold::ComparedOutput> comparedOutputs(const J& mapping);
// Consumer owns the scalar artifact; conversion is one stored-node/edge pass.
ComparisonResult compareArtifact(Document reference,
    const sentryward::scalar_fold::Artifact& kernel_artifact,J mapping,
    const ComparisonOptions& options={}, const ContextBuilder& build_context={});
// As above; `after_conversion` is called once the artifact has been converted (before the
// comparison), so that a caller that no longer reads the artifact can release it.
ComparisonResult compareArtifact(Document reference,
    const sentryward::scalar_fold::Artifact& kernel_artifact,J mapping,
    const ComparisonOptions& options, const ContextBuilder& build_context,
    const std::function<void()>& after_conversion);
// fromArtifact's document written to the spill store node by node, without building it in memory
// (document_spill.h records; read back with loadDocument). Refuses point outputs as fromArtifact does.
SpilledDocument spillArtifact(sentryward::spill::Store& store,const sentryward::scalar_fold::Artifact& a);
// The in-memory size of the artifact's conversion (its document's nodes and edges). O(nodes).
uint64_t artifactDocumentBytes(const sentryward::scalar_fold::Artifact&);
// compareArtifact whose conversion goes through the spill store: the document's records are written
// node by node while the artifact is read (no second in-memory copy), `after_conversion` then releases
// the artifact, and the document is read back. The same document, alignment, comparison and refusal
// reports as compareArtifact; peak memory is the artifact or the document, not both.
ComparisonResult compareArtifactThroughStore(Document reference,
    const sentryward::scalar_fold::Artifact& kernel_artifact,J mapping,
    const ComparisonOptions& options, const ContextBuilder& build_context,
    const std::function<void()>& after_conversion, sentryward::spill::Store& store);
// compareArtifact with the artifact already converted (fromArtifact): the same alignment, comparison
// and refusal reports.
ComparisonResult compareConverted(Document reference, Document converted, J mapping,
    const ComparisonOptions& options, const ContextBuilder& build_context);
}
