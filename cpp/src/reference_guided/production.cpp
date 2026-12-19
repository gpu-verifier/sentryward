#include "comparison.hpp"
#include "sentryward/reference_guided/production.h"
#include "output_adapter_utils.hpp"
#include "fixed_input_context.hpp"

namespace rg {
using namespace output_alignment_detail;
namespace {
Edge artifactEdge(const sentryward::scalar_fold::Ref& e) {
  return Edge(e.node,e.conversion,e.converted_type,e.pointer_provenance);
}
} // namespace
namespace {
// The document node of artifact node `i` (fromArtifact's conversion, one node).
template <class ArtifactNode>
RawNode artifactNode(const sentryward::scalar_fold::Artifact& a,size_t i,const ArtifactNode& n) {
  RawNode r;r.kind=sentryward::scalar_fold::kindName(n.kind);r.name=n.name;r.type=n.type;r.attributes=n.attributes;r.level=n.index_level;
  r.instruction=a.graph.instructionModes(i);
  for(const auto& e:n.operands)r.operands.push_back(artifactEdge(e));
  if(n.fold){r.level=n.fold->binder_level;r.count=n.fold->count;r.reducer=sentryward::scalar_fold::reducerName(n.fold->reducer);}
  return r;
}
J artifactMeta(const sentryward::scalar_fold::Artifact& a) {
  J meta={{"format","spverify.scalar-fold.v2"},{"numerical_semantics","ideal_real"},{"outputs",J::array()},{"output_families",J::array()}};
  for(const auto& f:a.output_families)meta["output_families"].push_back({{"allocation",f.allocation},{"offset",f.offset},{"element_bytes",f.element_bytes},{"shape",f.shape},{"strides_bytes",f.strides_bytes},{"body",edgeJson(artifactEdge(f.body))}});
  return meta;
}
} // namespace
// The artifact's conversion written to the spill store node by node (the records spillDocument writes
// for fromArtifact's document), without building the document. O(nodes + operands); resident: one chunk.
SpilledDocument spillArtifact(sentryward::spill::Store& store,const sentryward::scalar_fold::Artifact& a) {
  using namespace document_spill;
  if(!a.outputs.empty())throw Unsupported("point outputs require a family adapter");
  SpilledDocument s;s.nodes=a.graph.size();
  std::string b,record;b.reserve(kChunk);
  const auto flush=[&]{if(b.empty())return;s.extents.push_back(store.Write(b.data(),b.size()));s.bytes+=b.size();b.clear();};
  put_string(b,artifactMeta(a).dump());put_int<uint64_t>(b,s.nodes);flush();
  size_t i=0;
  for(const auto& n:a.graph.nodes()){record.clear();put_node(record,artifactNode(a,i++,n));if(b.size()+record.size()>kChunk)flush();b.append(record);}
  flush();
  return s;
}
Document fromArtifact(const sentryward::scalar_fold::Artifact& a) {
  Document d;d.nodes.reserve(a.graph.size());
  for(const auto& n:a.graph.nodes())d.nodes.push_back(artifactNode(a,d.nodes.size(),n));
  d.meta=artifactMeta(a);
  if(!a.outputs.empty())throw Unsupported("point outputs require a family adapter");
  return d;
}
std::shared_ptr<const ConditionSet> conditionSet(const sentryward::scalar_fold::BranchConditions& c) {
  auto set=std::make_shared<ConditionSet>();
  set->unavailable=c.unavailable;
  set->statistics={{"observations",c.observations},{"representative_instances",c.representative_instances},
      {"member_instances",c.member_instances},{"duplicate_visits",c.duplicate_visits},{"entries",c.entries.size()},
      {"nodes",c.graph.size()}};
  if(!c.unavailable.empty())return set;
  auto& nodes=set->document.nodes;nodes.reserve(c.graph.size());
  for(size_t i=0;i<c.graph.size();++i) {
    const auto& n=c.graph.nodes()[i];
    RawNode r;r.kind=sentryward::scalar_fold::kindName(n.kind);r.name=n.name;r.type=n.type;r.attributes=n.attributes;r.level=n.index_level;
    r.instruction=c.graph.instructionModes(i);
    for(const auto& e:n.operands)r.operands.push_back(artifactEdge(e));
    if(n.fold){r.level=n.fold->binder_level;r.count=n.fold->count;r.reducer=sentryward::scalar_fold::reducerName(n.fold->reducer);}
    nodes.push_back(std::move(r));
  }
  set->document.meta={{"format","spverify.scalar-fold.v2"},{"numerical_semantics","ideal_real"},{"outputs",J::array()},
      {"output_families",J::array()}};
  // Free index levels per node, in the topological order of the graph (Importer::free's rule).
  set->free.reserve(nodes.size());
  for(size_t i=0;i<nodes.size();++i) {
    const auto& n=nodes[i];
    std::set<Id> fs;
    for(const auto& e:n.operands) {
      if(e.node>=i)throw std::logic_error("branch conditions: graph not topologically ordered");
      fs.insert(set->free[e.node].begin(),set->free[e.node].end());
    }
    if(n.kind=="Index")fs={n.level};
    if(n.kind=="Fold" && n.operands.size()==2) {
      fs=std::set<Id>(set->free[n.operands[0].node].begin(),set->free[n.operands[0].node].end());
      if(n.count)for(Id v:set->free[n.operands[1].node])if(v!=n.level)fs.insert(v);
    }
    set->free.emplace_back(fs.begin(),fs.end());
  }
  set->entries.reserve(c.entries.size());
  for(const auto& e:c.entries) {
    ConditionSet::Entry x;
    x.value=artifactEdge(e.value);x.required=e.required;x.member=e.member;x.line=e.line;x.thread=e.thread;
    x.visit=e.visit;x.decision=e.decision;x.cta=e.cta;
    set->entries.push_back(std::move(x));
  }
  return set;
}
uint64_t artifactDocumentBytes(const sentryward::scalar_fold::Artifact& a) {
  uint64_t bytes=uint64_t(a.graph.size())*sizeof(RawNode);
  for(const auto& n:a.graph.nodes())bytes+=uint64_t(n.operands.size())*sizeof(Edge);
  return bytes;
}
std::map<std::string,sentryward::scalar_fold::ComparedOutput> comparedOutputs(const J& mapping) {
  std::map<std::string,sentryward::scalar_fold::ComparedOutput> result;
  try {
    for(const auto& m:outputTensors(mapping)) {
      sentryward::scalar_fold::ComparedOutput layout{input_unsigned(m.at("right_offset")),input_unsigned(m.at("element_bytes")),
          m.at("shape").get<std::vector<uint64_t>>(),m.at("right_strides_bytes").get<std::vector<uint64_t>>(),
          output_alignment_detail::uncomparedBoxes(m)};
      if(!result.emplace(m.at("right_allocation").get<std::string>(),std::move(layout)).second)return {};
    }
  } catch(const std::exception&) {return {};}
  return result;
}
// An input declaration the alignment refuses (uncompared outputs, alignOutputs): invalid_input.
static ComparisonResult invalidInputReport(const InvalidInput& e) {
  return ComparisonResult::from_report({{"status","invalid_input"},{"blocked_stage","object_adapter"},{"reason",e.code},
      {"diagnostics",J::array({{{"code",e.code},{"stage","equivalence_import"},{"message",e.what()},{"details",e.details}}})}});
}
ComparisonResult compareArtifact(Document reference,const sentryward::scalar_fold::Artifact& kernel_artifact,J mapping,const ComparisonOptions& options,const ContextBuilder& build_context) {
  return compareArtifact(std::move(reference),kernel_artifact,std::move(mapping),options,build_context,{});
}
ComparisonResult compareArtifact(Document reference,const sentryward::scalar_fold::Artifact& kernel_artifact,J mapping,const ComparisonOptions& options,const ContextBuilder& build_context,const std::function<void()>& after_conversion) {
  try {auto kernel=fromArtifact(kernel_artifact);if(after_conversion)after_conversion();alignOutputs(reference,kernel,mapping);return compare(std::move(reference),std::move(kernel),std::move(mapping),options,{}, {},build_context);}
  catch(const InvalidInput& e){return invalidInputReport(e);}
  catch(const Unsupported& e){return ComparisonResult::from_report({{"status","translation_or_supported_fragment_blocked"},{"blocked_stage","object_adapter"},{"reason",e.code},{"diagnostics",J::array({{{"code",e.code},{"stage","equivalence_import"},{"message",e.what()},{"details",e.details}}})}});}
  catch(const std::bad_alloc& e){return ComparisonResult::from_report({{"status","allocation_failed"},{"blocked_stage","object_adapter"},{"reason","memory_allocation_failed"},{"message",e.what()}});}
  catch(const std::exception& e){return ComparisonResult::from_report({{"status","internal_error"},{"blocked_stage","object_adapter"},{"reason","unexpected_exception"},{"message",e.what()}});}
}

ComparisonResult compareArtifactThroughStore(Document reference,const sentryward::scalar_fold::Artifact& kernel_artifact,J mapping,const ComparisonOptions& options,const ContextBuilder& build_context,const std::function<void()>& after_conversion,sentryward::spill::Store& store) {
  try {
    auto spilled=spillArtifact(store,kernel_artifact);
    if(after_conversion)after_conversion();
    auto kernel=loadDocument(store,spilled);
    alignOutputs(reference,kernel,mapping);return compare(std::move(reference),std::move(kernel),std::move(mapping),options,{}, {},build_context);}
  catch(const InvalidInput& e){return invalidInputReport(e);}
  catch(const Unsupported& e){return ComparisonResult::from_report({{"status","translation_or_supported_fragment_blocked"},{"blocked_stage","object_adapter"},{"reason",e.code},{"diagnostics",J::array({{{"code",e.code},{"stage","equivalence_import"},{"message",e.what()},{"details",e.details}}})}});}
  catch(const std::bad_alloc& e){return ComparisonResult::from_report({{"status","allocation_failed"},{"blocked_stage","object_adapter"},{"reason","memory_allocation_failed"},{"message",e.what()}});}
  catch(const std::exception& e){return ComparisonResult::from_report({{"status","internal_error"},{"blocked_stage","object_adapter"},{"reason","unexpected_exception"},{"message",e.what()}});}
}
ComparisonResult compareConverted(Document reference,Document kernel,J mapping,const ComparisonOptions& options,const ContextBuilder& build_context) {
  try {alignOutputs(reference,kernel,mapping);return compare(std::move(reference),std::move(kernel),std::move(mapping),options,{}, {},build_context);}
  catch(const InvalidInput& e){return invalidInputReport(e);}
  catch(const Unsupported& e){return ComparisonResult::from_report({{"status","translation_or_supported_fragment_blocked"},{"blocked_stage","object_adapter"},{"reason",e.code},{"diagnostics",J::array({{{"code",e.code},{"stage","equivalence_import"},{"message",e.what()},{"details",e.details}}})}});}
  catch(const std::bad_alloc& e){return ComparisonResult::from_report({{"status","allocation_failed"},{"blocked_stage","object_adapter"},{"reason","memory_allocation_failed"},{"message",e.what()}});}
  catch(const std::exception& e){return ComparisonResult::from_report({{"status","internal_error"},{"blocked_stage","object_adapter"},{"reason","unexpected_exception"},{"message",e.what()}});}
}
} // namespace rg

namespace rg::fixed_input {
J metadata(const std::filesystem::path &path,const std::string *contents,std::string &hash) {
  if(!contents)reject("cannot open "+path.string());
  constexpr size_t maximum=32*1024*1024;
  if(contents->size()>maximum)reject("metadata size cap");
  hash=sha256Hex(*contents);return J::parse(*contents);
}
std::size_t bind(EquivalenceContext &context,const J &input,const J &report,const J *provenance,
                 const J &mapping,const std::string &input_hash,std::string &provenance_hash) {
  if(provenance)
    context.fixed_inputs=decode(input,report,*provenance,mapping,input_hash,provenance_hash);
  else context.fixed_inputs=decode_binding(input,report,mapping,input_hash,provenance_hash);
  for (auto& fixed : context.fixed_inputs)
    fixed.reason = "current verified fixed-read-only input; input sha256=" + input_hash +
                   "; provenance sha256=" + provenance_hash;
  return context.fixed_inputs.size();
}
} // namespace rg::fixed_input
