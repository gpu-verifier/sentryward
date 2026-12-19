#pragma once
#include "equivalence_context.hpp"
#include "sentryward/reference_guided/fixed_input.h"
#include "sentryward/value_analysis/memory_actions.h"
#include "sentryward/support/sha256.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <iterator>

namespace rg {
namespace fixed_input {
inline void reject(const std::string &reason) {
  throw Unsupported("comparison context: "+reason);
}
// The lowercase hex SHA-256 of `bytes` (hashes bind the exact saved bytes).
inline std::string sha256Hex(std::string_view bytes) {
  const auto digest=sentryward::Sha256Of(bytes.data(),bytes.size());
  if(!digest)reject("hash failed");
  return sentryward::HexDigest(*digest);
}
inline void fields(const J &value,std::initializer_list<const char*> allowed) {
  if(!value.is_object())reject("expected object");
  std::set<std::string> names;for(const char *name:allowed)names.insert(name);
  for(auto it=value.begin();it!=value.end();++it)
    if(!names.contains(it.key()))reject("unknown field "+it.key());
}
inline uint64_t natural(const J &value) {
  if(!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>()<0))
    reject("expected nonnegative integer");
  return value.get<uint64_t>();
}
struct Layout {
  Z offset, target_offset;
  unsigned bytes;
  std::vector<Z> shape, strides, target_strides;
};
inline Layout layout(const J &value) {
  fields(value,{"source_offset","target_offset","element_bytes","shape","source_strides_bytes","target_strides_bytes"});
  Layout result;
  const auto bytes=natural(value.at("element_bytes"));
  if(bytes!=4 && bytes!=8)reject("fixed integer storage width must be 4 or 8 bytes");
  result.bytes=static_cast<unsigned>(bytes);
  result.offset=natural(value.value("source_offset",J(0)));
  result.target_offset=natural(value.value("target_offset",J(0)));
  const auto &shape=value.at("shape"),&strides=value.at("source_strides_bytes");
  const auto &target=value.contains("target_strides_bytes")?value.at("target_strides_bytes"):strides;
  if(!shape.is_array() || shape.empty() || shape.size()>64 || !strides.is_array() ||
     !target.is_array() || shape.size()!=strides.size() || shape.size()!=target.size())
    reject("invalid fixed input layout rank");
  std::vector<std::pair<Z,Z>> dimensions;
  for(size_t i=0;i<shape.size();++i) {
    Z count=natural(shape[i]),stride=natural(strides[i]),to=natural(target[i]);
    if(count==0 || stride==0 || to==0)reject("nonpositive fixed input layout");
    result.shape.push_back(count);result.strides.push_back(stride);result.target_strides.push_back(to);
    if(count>1)dimensions.emplace_back(stride,count);
  }
  std::sort(dimensions.begin(),dimensions.end());Z span=bytes;
  for(const auto &[stride,count]:dimensions) {
    if(stride!=span)reject("fixed input source layout is not dense permutation");
    span*=count;
  }
  return result;
}
inline std::vector<Z> coordinates(const Layout &view,const Z &byte_offset) {
  const Z relative=byte_offset-view.offset;
  Z extent=view.bytes;for(const Z &count:view.shape)extent*=count;
  if(relative<0 || relative+view.bytes>extent || relative%view.bytes!=0)
    reject("fixed input element outside layout or unaligned");
  std::vector<Z> result;Z reconstructed=0;
  for(size_t i=0;i<view.shape.size();++i) {
    Z coordinate=(relative/view.strides[i])%view.shape[i];
    result.push_back(coordinate);reconstructed+=coordinate*view.strides[i];
  }
  if(reconstructed!=relative)reject("fixed input layout coordinate mismatch");
  return result;
}
// Whether the native run listed `raw` as a kernel-only fixed input (right_inputs.fixed_only).
inline bool fixed_only(const J &mapping,const std::string &raw) {
  const auto side=mapping.find("right_inputs");
  if(side==mapping.end() || !side->contains("fixed_only"))return false;
  const auto &list=side->at("fixed_only");
  return list.is_array() && std::any_of(list.begin(),list.end(),[&](const J &item){return item.is_string() && item.get<std::string>()==raw;});
}
inline std::map<std::string,std::string> identities(const J &mapping,const char *side) {
  const auto &table=mapping.at(side).at("allocations");
  if(!table.is_object() || table.size()>4096)reject("invalid input identities");
  std::map<std::string,std::string> result;std::set<std::string> shared;
  for(auto it=table.begin();it!=table.end();++it) {
    if(!it.value().is_string())reject("invalid shared identity");
    auto name=it.value().get<std::string>();
    if(it.key().empty() || it.key().size()>8192 || name.empty() || name.size()>4096 || !shared.insert(name).second)
      reject("noninjective or invalid input identity");
    result.emplace(it.key(),std::move(name));
  }
  return result;
}
// Pure JSON-to-native conversion, separately testable from file transport.
inline std::vector<FixedInputElement> decode_verified(const J &input,const J &report,
                                            const J &mapping,const std::string &input_hash,
                                            const std::string &context_hash) {
  if(input.value("schema","")!="spverify.kernel-input/v1")reject("unsupported kernel input schema");
  const auto &arrays=input.at("shape_arrays");
  if(report.value("status","")!="race_free" || !report.value("memory_analysis_complete",false))
    reject("read-only validation missing");
  const auto &front=report.at("frontend");
  const auto &contract=front.at("frontend_assumptions").at("shape_input_contract");
  if(report.contains("frontend_assumptions") && report.at("frontend_assumptions").contains("shape_input_contract") &&
     report.at("frontend_assumptions").at("shape_input_contract")!=contract)
    reject("conflicting read-only contracts");
  if(contract.value("kind","")!="fixed_read_only" || contract.value("origin","")!="shape_arrays")
    reject("read-only scope missing");
  const auto &declarations=input.at("declarations"),&regions=contract.at("regions"),&objects=front.at("input_objects");
  for(const J *records:{&arrays,&declarations,&regions,&objects})
    if(!records->is_array() || records->size()>4096)reject("invalid scope records");
  if(arrays.empty())reject("empty fixed input scope");
  std::map<std::pair<uint64_t,uint64_t>,const J*> pointers;
  for(const auto &entry:declarations)if(entry.value("type","")=="pointer") {
    auto key=std::pair(natural(entry.at("parameter")),natural(entry.value("offset",J(0))));
    if(!pointers.emplace(key,&entry).second)reject("duplicate pointer declaration");
  }
  std::set<std::pair<std::string,uint64_t>> recorded;
  for(const auto &entry:objects)
    if(natural(entry.at("bytes"))==8 && entry.value("source","")=="declaration")
      recorded.emplace(entry.at("object").get<std::string>(),natural(entry.value("offset",J(0))));
  std::map<std::string,const J*> by_resource;
  for(const auto &entry:regions)
    if(!by_resource.emplace(entry.at("resource").get<std::string>(),&entry).second)
      reject("duplicate read-only resource");
  const auto left=identities(mapping,"left_inputs"),right=identities(mapping,"right_inputs");
  std::map<std::string,std::string> reference;
  for(const auto &[raw,shared]:left)reference.emplace(shared,raw);
  std::set<std::string> supplied;
  std::vector<FixedInputElement> result;
  for(const auto &array:arrays) {
    fields(array,{"parameter","offset","element_type","shapes"});
    const auto parameter=natural(array.at("parameter")),offset=natural(array.value("offset",J(0)));
    const std::string resource="input.arg"+std::to_string(parameter)+"."+std::to_string(offset);
    if(!supplied.insert(resource).second || !by_resource.contains(resource))reject("missing or duplicate fixed resource");
    const auto &region=*by_resource.at(resource);
    const auto object=region.at("allocation").get<std::string>();
    const auto pointer=pointers.find({parameter,offset});
    if(object.empty() || object.size()>4096 || pointer==pointers.end() ||
       pointer->second->value("object","")!=object || !recorded.contains({object,offset}))
      reject("pointer identity missing");
    const auto raw=sentryward::value_analysis::AllocationIdentity("global",object);
    // A kernel-only fixed array (fixed_only_inputs, listed by the native run when the reference
    // reads it as no tensor and receives its values only as scalars bound to these same
    // shape_arrays records): its elements are substituted on the kernel side only.
    const bool kernel_only=!left.contains(raw) && fixed_only(mapping,raw);
    if(!right.contains(raw) || (!kernel_only && !reference.contains(right.at(raw))))
      reject("fixed input lacks common identity");
    const auto &shared=right.at(raw);
    const auto kernel=layout(mapping.at("right_inputs").at("layouts").at(raw));
    if(!kernel_only) {
      const auto ref=layout(mapping.at("left_inputs").at("layouts").at(reference.at(shared)));
      if(ref.shape!=kernel.shape || ref.bytes!=kernel.bytes ||
         ref.target_strides!=kernel.target_strides || ref.target_offset!=kernel.target_offset)
        reject("fixed input canonical layout mismatch");
    }
    const auto type=array.value("element_type",std::string("s32"));
    if(type!="s32" && type!="u32" && type!="s64" && type!="u64")reject("unsupported fixed element type");
    const unsigned bits=type.ends_with("32")?32:64,bytes=bits/8;
    if(bytes!=kernel.bytes)reject("fixed input type/storage mismatch");
    const auto &rows=array.at("shapes");
    if(!rows.is_array() || rows.empty())reject("invalid fixed element rows");
    Z position=natural(region.at("byte_offset")),first=position;size_t rank=0;
    for(const auto &row:rows) {
      if(!row.is_array() || row.empty() || (rank && rank!=row.size()))reject("invalid fixed element row rank");
      rank=row.size();
      for(const auto &value:row) {
        if(result.size()>=fixed_input_element_limit)reject("fixed element count cap");
        Z literal=natural(value);
        if(literal>(type[0]=='s'?Z(pow2(bits-1)-1):Z(pow2(bits)-1)))reject("fixed literal outside integer type");
        auto coordinate=coordinates(kernel,position);
        result.push_back({shared,type,std::move(coordinate),Q(literal),
          "legacy comparison context sha256="+context_hash+"; input sha256="+input_hash+"; "+resource});
        position+=bytes;
      }
    }
    if(position-first!=Z(natural(region.at("bytes"))))reject("fixed region width mismatch");
  }
  if(supplied.size()!=by_resource.size())reject("extra read-only regions");
  return result;
}
inline std::vector<FixedInputElement> decode(const J &input,const J &report,const J &provenance,
                                            const J &mapping,const std::string &input_hash,
                                            const std::string &context_hash) {
  if(provenance.at("optimized_input_sha256")!=input_hash ||
     provenance.at("scope_shape_arrays")!=input.at("shape_arrays"))
    reject("provenance scope mismatch");
  return decode_verified(input,report,mapping,input_hash,context_hash);
}

// Binding provenance is metadata for the same fixed-input checks, not new premises.
// Hash only its serialized object; relocating the containing file cannot change scope.
inline std::vector<FixedInputElement> decode_binding(
    const J &input, const J &report, const J &mapping,
    const std::string &input_hash, std::string &provenance_hash) {
  if(!mapping.contains("provenance")) {
    provenance_hash.clear();
    return decode_verified(input,report,mapping,input_hash,"current-native-run");
  }
  const auto &provenance=mapping.at("provenance");
  if(!provenance.is_object())reject("binding provenance must be an object");
  const auto bytes=provenance.dump();
  provenance_hash=sha256Hex(bytes);
  return decode(input,report,provenance,mapping,input_hash,provenance_hash);
}

} // namespace fixed_input

inline J fixed_input_context_report(const PreparedContext &context) {
  // Distinct configured elements that either side used; `applied` lists each use with its side.
  std::set<size_t> used(context.reference_fixed_inputs.begin(),context.reference_fixed_inputs.end());
  used.insert(context.kernel_fixed_inputs.begin(),context.kernel_fixed_inputs.end());
  J result={{"configured_elements",context.fixed_inputs.size()},
            {"applied_elements",used.size()},
            {"configured",J::array()},{"applied",J::array()}};
  auto describe=[](const FixedInputElement &entry) {
    J coordinates=J::array();
    for(const Z &coordinate:entry.coordinates)coordinates.push_back(coordinate.str());
    return J{{"input",entry.input},{"interpretation",entry.interpretation},
      {"coordinates",coordinates},{"value",str(entry.value)},{"reason",entry.reason}};
  };
  for(const auto &entry:context.fixed_inputs)result["configured"].push_back(describe(entry));
  for(size_t index:context.reference_fixed_inputs) {
    J entry=describe(context.fixed_inputs.at(index));entry["side"]="left";
    result["applied"].push_back(std::move(entry));
  }
  for(size_t index:context.kernel_fixed_inputs) {
    J entry=describe(context.fixed_inputs.at(index));entry["side"]="right";
    result["applied"].push_back(std::move(entry));
  }
  return result;
}
} // namespace rg
