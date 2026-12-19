#include "tensor_maps.h"
#include "resources.h"

namespace sentryward::frontend::ptx {
namespace {
[[noreturn]] void Fail(const std::string &message) {
  throw ExecutionError("nonconstant_tma_descriptor",0,message);
}
Scalar Operand(const ExecutionProgram &program,const ExecutedInstruction &event,std::string text) {
  text=Trim(text); if (text.starts_with('[') && text.ends_with(']')) text=Trim(std::string_view(text).substr(1,text.size()-2));
  auto split=SplitAddress(text); if (!split) return {};
  Scalar value;
  if (auto known=detail::ExecutionStorage::Value(program,event,split->first)) value=*known;
  else if (program.config.parameters.contains(split->first)) value=program.config.parameters.at(split->first);
  else if (auto number=ParseInteger(split->first)) value=*number;
  value=PlainValue(value); // a table atom (class mode) as the integer or pointer it stands for
  if (auto pointer=std::get_if<AllocationPointer>(&value)) { pointer->offset+=split->second; return value; }
  if (auto number=ScalarInteger(value)) return Integer(*number+split->second);
  return {};
}
}
bool TensorMapReplaceHasValue(const Instruction &i) {
  return !(i.modifiers.size()>2 && (i.modifiers[2]=="alloc_small" || i.modifiers[2]=="alloc_large"));
}
void ApplyTensorMapReplace(TensorMapFields &fields,const Instruction &i,std::optional<std::int64_t> ordinal,Scalar value) {
  const auto &field=i.modifiers.at(2);
  const std::pair<std::string,std::optional<std::int64_t>> alloc{"alloc_class",{}};
  if (field=="alloc_small" || field=="alloc_large") { fields[alloc]=Integer(field=="alloc_large"); return; }
  fields[{field,ordinal}]=std::move(value);
  if (field!="global_address") return;
  const auto qualifier=i.modifiers.size()>3?i.modifiers[3]:std::string();
  if (qualifier=="alloc_small" || qualifier=="alloc_large") fields[alloc]=Integer(qualifier=="alloc_large");
  else if (qualifier!="alloc_same" && fields.contains(alloc)) fields[alloc]=Integer(0);
}
std::optional<nlohmann::json> MatchTensorMapTemplate(const nlohmann::json &fixed_input,const Scalar &bytes) {
  const auto *value=std::get_if<Integer>(&bytes);
  if (!value || *value<0 || !fixed_input.contains("tensor_map_templates")) return {};
  for (const auto &entry : fixed_input.at("tensor_map_templates")) {
    const auto &hex=entry.at("bytes_hex").get_ref<const std::string &>();
    Integer expected=0;
    for (std::size_t k=128;k-->0;) expected=(expected<<8) | Integer(std::stoul(hex.substr(2*k,2),nullptr,16));
    if (expected==*value) return entry.at("descriptor");
  }
  return {};
}
nlohmann::json DecodeTensorMap(const TensorMapFields &fields,const AllocationPointer &destination) {
  auto value=[&](std::string field,std::optional<std::int64_t> index={}) -> Scalar {
    auto found=fields.find({field,index}); return found==fields.end()?Scalar{}:found->second;
  };
  auto number=[&](std::string field,std::optional<std::int64_t> index={}) -> std::int64_t {
    auto n=ScalarInteger(value(field,index));
    if (!n || *n<INT64_MIN || *n>INT64_MAX) Fail("runtime tensor map has unresolved "+field);
    return n->convert_to<std::int64_t>();
  };
  // A partial update need not supply the descriptor's structural fields.
  const auto rank_value=ScalarInteger(value("rank"));
  bool structural=rank_value && *rank_value>=0 && *rank_value<5;
  for (const auto *field : {"elemtype","interleave_layout","fill_mode","swizzle_mode"})
    structural=structural && ScalarInteger(value(field)).has_value();
  if (structural)
    for (std::int64_t axis=0;axis<=rank_value->convert_to<std::int64_t>();++axis)
      structural=structural && ScalarInteger(value("box_dim",axis)).has_value() &&
                 ScalarInteger(value("element_stride",axis)).has_value();
  if (!structural) {
    nlohmann::json updates=nlohmann::json::array();
    for (const auto &[key,v] : fields) {
      nlohmann::json encoded=nullptr;
      if (auto n=ScalarInteger(v)) encoded=n->convert_to<std::string>();
      else if (auto p=std::get_if<AllocationPointer>(&v))
        encoded={{"resource",p->resource},{"offset",p->offset.convert_to<std::string>()}};
      updates.push_back({{"field",key.first},{"index",key.second?nlohmann::json(*key.second):nlohmann::json(nullptr)},
                         {"value",encoded}});
    }
    return {{"runtime_updates",updates},{"partial_descriptor",true},
            {"allocation_location",{destination.resource,Unsigned(destination.offset,"tensor map location")}}};
  }
  const auto rank=number("rank")+1;
  const auto global=value("global_address");
  const auto *pointer=std::get_if<AllocationPointer>(&global);
  if (rank<1 || rank>5) Fail("runtime tensor map rank is invalid");
  if (number("elemtype")!=6 || number("interleave_layout")!=0 || number("fill_mode")!=0)
    Fail("runtime tensor map requires f16, no interleave and zero fill");
  const auto swizzle=number("swizzle_mode");
  if (swizzle<0 || swizzle>3) Fail("unsupported runtime tensor map swizzle");
  auto vector=[&](const char *name,std::int64_t count,bool abstract=false) {
    nlohmann::json result=nlohmann::json::array();
    for (std::int64_t k=0;k<count;++k) {
      if (abstract && !ScalarInteger(value(name,k))) { result.push_back(nullptr); continue; }
      const auto n=number(name,k); if (n<=0) Fail("invalid tensor map dimension"); result.push_back(n);
    }
    return result;
  };
  const auto box=vector("box_dim",rank);
  Integer bytes=2; for (const auto &n : box) bytes*=n.get<std::int64_t>();
  const auto offset=pointer?nlohmann::json(Unsigned(pointer->offset,"tensor map base")):nlohmann::json(nullptr);
  auto strides=vector("global_stride",rank-1,true); strides.insert(strides.begin(),2);
  nlohmann::json result={{"resource",pointer?pointer->resource:"unresolved"},{"base_byte_offset",offset},{"rank",rank},{"element_bytes",2},
      {"symbolic_global",!pointer || std::any_of(strides.begin(),strides.end(),[](const auto &v){return v.is_null();})},
      {"global_shape",vector("global_dim",rank,true)},{"coordinate_strides_bytes",strides},
      {"box_shape",box},{"element_strides",vector("element_stride",rank)},
      {"transfer_bytes",Unsigned(bytes,"tensor map payload")},{"swizzle",std::array{"none","32B","64B","128B"}[swizzle]},
      {"interleave","none"},{"oob_fill","zero"},
      {"allocation_location",{destination.resource,Unsigned(destination.offset,"tensor map location")}}};
  if (ScalarInteger(value("alloc_class"))==Integer(1)) result["alloc_class"]="large";
  return result;
}
 nlohmann::json ResolveTensorMap(const nlohmann::json &descriptor,unsigned rank) {
  if (!descriptor.value("partial_descriptor",false)) return descriptor;
  TensorMapFields fields;
  for (const auto &update : descriptor.value("runtime_updates",nlohmann::json::array())) {
    std::optional<std::int64_t> axis;
    if (!update.at("index").is_null()) axis=update.at("index").get<std::int64_t>();
    const auto &v=update.at("value"); Scalar value;
    if (v.is_string()) value=Integer(v.get<std::string>());
    else if (v.is_object()) value=AllocationPointer{v.at("resource").get<std::string>(),Integer(v.at("offset").get<std::string>()),{}};
    fields[{update.at("field").get<std::string>(),axis}]=value;
  }
  if (!fields.contains({"rank",{}})) fields[{"rank",{}}]=Integer(rank-1);
  if (descriptor.contains("initial_descriptor")) {
    auto result=descriptor.at("initial_descriptor");
    result.erase("parameter_location");
    result["allocation_location"]=descriptor.at("allocation_location");
    for (const auto &update : descriptor.at("runtime_updates")) {
      const auto name=update.at("field").get<std::string>();
      const auto &v=update.at("value");
      if (name=="global_address") {
        result["resource"]=v.is_object()?v.at("resource"):nlohmann::json("unresolved");
        result["base_byte_offset"]=v.is_object()?nlohmann::json(Unsigned(Integer(v.at("offset").get<std::string>()),"tensor map base")):nlohmann::json(nullptr);
        result["symbolic_global"]=!v.is_object();
      } else if (name=="global_dim" || name=="global_stride") {
        const auto axis=update.at("index").get<unsigned>();
        if (axis+(name=="global_stride")>=rank) continue;
        auto number=v.is_null()?nlohmann::json(nullptr):nlohmann::json(Unsigned(Integer(v.get<std::string>()),"tensor map dimension"));
        if (name=="global_dim" && axis==0 && result.value("packed_element_bits",0)==4 && !number.is_null()) {
          const auto n=number.get<std::uint64_t>();
          if (n%2) throw SemanticError("nonconstant_tma_descriptor","packed tensor map dimension must contain whole bytes");
          number=n/2;
        }
        result[name=="global_dim"?"global_shape":"coordinate_strides_bytes"][axis+(name=="global_stride")]=number;
      } else if (name=="alloc_class") {
        // Allocation class (PTX ISA 9.5): only "large" constrains TMA (layouts: out-of-boundary access).
        if (v.is_string() && Integer(v.get<std::string>())==1) result["alloc_class"]="large";
        else result.erase("alloc_class");
      } else {
        throw SemanticError("unsupported_tma_descriptor_update","initial descriptor update not implemented: "+name);
      }
    }
    if (result.value("device_template",false)) {
      // A device template states no global field: the kernel's replace instructions must set the
      // global address, every global dimension and every outer stride of the descriptor's rank.
      result.erase("device_template");
      std::string missing;
      auto note=[&](const std::string &field) { if (!missing.empty()) missing+=", "; missing+=field; };
      if (!result.contains("resource")) note("global_address");
      for (unsigned axis=0;axis<rank;++axis) {
        if (result.at("global_shape").size()<=axis || result.at("global_shape")[axis].is_null()) note("global_dim["+std::to_string(axis)+"]");
        if (axis && (result.at("coordinate_strides_bytes").size()<=axis || result.at("coordinate_strides_bytes")[axis].is_null()))
          note("global_stride["+std::to_string(axis-1)+"]");
      }
      if (result.value("rank",rank)!=rank) throw SemanticError("tma_opcode_rank","descriptor rank disagrees with opcode");
      if (!missing.empty()) throw SemanticError("missing_tma_descriptor","device-built TMA descriptor lacks global fields: "+missing);
    }
    return result;
  }
  std::string missing;
  auto require=[&](const char *name,std::optional<std::int64_t> axis={}) {
    if (!ScalarInteger(fields[{name,axis}])) {
      if (!missing.empty()) missing+=", ";
      missing+=name; if (axis) missing+="["+std::to_string(*axis)+"]";
    }
  };
  for (const auto *name : {"rank","elemtype","interleave_layout","fill_mode","swizzle_mode"}) require(name);
  for (unsigned axis=0;axis<rank;++axis) { require("box_dim",axis); require("element_stride",axis); }
  if (!missing.empty()) throw SemanticError("missing_tma_descriptor","TMA descriptor lacks structural fields: "+missing);
  if (ScalarInteger(fields.at({"rank",{}}))!=Integer(rank-1))
    throw SemanticError("tma_opcode_rank","descriptor rank disagrees with opcode");
  const auto &location=descriptor.at("allocation_location");
  return DecodeTensorMap(fields,AllocationPointer{location.at(0).get<std::string>(),Integer(location.at(1).get<std::uint64_t>()),{}});
}
void PublishTensorMap(nlohmann::json &maps,const nlohmann::json &decoded) {
  // The location's current version; a rewrite supersedes it, and dynamic lookups skip superseded maps.
  for (auto it=maps.begin();it!=maps.end();++it)
    if (!it.value().value("superseded",false) &&
        it.value().value("allocation_location",nlohmann::json())==decoded.at("allocation_location")) {
      if (it.value()==decoded) return;
      it.value()["superseded"]=true;
      break;
    }
  maps["runtime."+std::to_string(maps.size())]=decoded;
}
namespace {
// The initialized-bytes rule (shared_execution.h) for tensor maps patched in global memory (tensormap.replace ...
// .global; a kernel copies a parameter map into a workspace slot and patches it there): a map
// some TMA of this CTA uses while bytes of its 128 were never written by this CTA's threads is
// undefined behavior (tensor_map_uninitialized_bytes). Written bytes: st (global or generic) through a
// known pointer into the map's object; any other global write that may reach the object (an unknown
// address, atom / red / cp / multimem / tensormap into it) leaves the check undecided. Writes by other
// CTAs are not seen by this CTA's program (a write of another CTA into this slot would be unordered
// with this CTA's use). A map with every byte written, or not used, is refused (global tensor maps
// are not modeled). O(executed instructions).
void CheckGlobalTensorMaps(const ExecutionProgram &program,
                           const std::map<std::pair<std::string,Integer>,std::uint32_t> &maps) {
  using Location=std::pair<std::string,Integer>;
  std::set<std::string> objects;
  for (const auto &[location,line] : maps) { (void)line; objects.insert(location.first); }
  std::map<std::string,std::map<Integer,Integer>> written;  // object -> begin -> end
  bool undecided=false;
  std::map<Location,std::uint32_t> uses;
  std::map<Location,std::set<std::uint32_t>> writer_lines;
  for (const auto &lane : program.lane_traces)
    for (std::size_t index=0;index<lane.instructions.size();++index) {
      const auto &metadata=detail::ExecutionStorage::Metadata(lane.instructions,index);
      if (metadata.predicate_value()==false) continue;
      const auto &i=program.function->instructions[metadata.instruction_id()];
      const auto event=detail::ExecutionStorage::Read(lane.instructions,index);
      const auto ops=OperandTexts(*program.module,i);
      const auto space=i.semantics.memory_space.value_or("");
      const bool global=space=="global" || space=="generic";
      if (i.semantics.operation=="tma_bulk_tensor" || i.semantics.operation=="tma_load_complete_tx") {
        const bool store=i.semantics.operation=="tma_bulk_tensor";
        auto text=Trim(ops.at(store?0:1));
        if (text.starts_with('[')) text.erase(0,1);
        const auto v=Operand(program,event,text.substr(0,text.find(',')));
        if (const auto *p=std::get_if<AllocationPointer>(&v))
          for (const auto &[location,line] : maps) {
            (void)line;
            if (location.first==p->resource && location.second==p->offset) uses.try_emplace(location,i.line);
          }
        continue;
      }
      if (!global || ops.empty()) continue;
      const bool plain_store=i.opcode=="st" && !Has(i,"async") && !Has(i,"bulk");
      const bool other_write=!plain_store && (i.opcode=="atom" || i.opcode=="red" || i.opcode=="multimem" ||
          (i.opcode=="cp" && !Has(i,"tensor")) || (i.opcode=="tensormap" && Has(i,"cp_fenceproxy")) ||
          (i.opcode=="st" && (Has(i,"async") || Has(i,"bulk"))));
      if (!plain_store && !other_write) continue;
      const std::size_t operand=i.opcode=="atom"?1:0;
      if (operand>=ops.size()) { undecided=true; continue; }
      const auto v=Operand(program,event,ops.at(operand));
      const auto *p=std::get_if<AllocationPointer>(&v);
      if (!p) { if (!std::holds_alternative<ParameterPointer>(v)) undecided=true; continue; }
      if (!objects.contains(p->resource)) continue;
      if (other_write || !i.memory_width) { undecided=true; continue; }
      auto &intervals=written[p->resource];
      Integer begin=p->offset, end=p->offset+Integer(*i.memory_width);
      auto it=intervals.upper_bound(begin);
      if (it!=intervals.begin() && std::prev(it)->second>=begin) --it;
      while (it!=intervals.end() && it->first<=end) { begin=std::min(begin,it->first); end=std::max(end,it->second); it=intervals.erase(it); }
      intervals.emplace(begin,end);
      for (const auto &[location,line] : maps) {
        (void)line;
        if (location.first==p->resource && p->offset<location.second+128 && location.second<p->offset+Integer(*i.memory_width))
          writer_lines[location].insert(i.line);
      }
    }
  if (undecided) return;
  for (const auto &[location,use_line] : uses) {
    std::vector<std::pair<Integer,Integer>> gaps;
    const auto &intervals=written[location.first];
    Integer at=location.second; const Integer end=location.second+128;
    for (const auto &[b,e] : intervals) {
      if (e<=at) continue;
      if (b>=end) break;
      if (b>at) gaps.emplace_back(at,b);
      at=std::max(at,e);
      if (at>=end) break;
    }
    if (at<end) gaps.emplace_back(at,end);
    if (gaps.empty()) continue;
    std::string ranges, writers;
    for (const auto &[a,b] : gaps)
      ranges+=(ranges.empty()?"":", ")+(a-location.second).convert_to<std::string>()+".."+(b-location.second-1).convert_to<std::string>();
    for (const auto line : writer_lines[location]) writers+=(writers.empty()?"":", ")+std::to_string(line);
    throw ExecutionError("tensor_map_uninitialized_bytes",use_line,
        "tensor map in global memory (patched by tensormap.replace at PTX line "+std::to_string(maps.at(location))+
        ") used by the TMA at PTX line "+std::to_string(use_line)+": bytes "+ranges+" of its 128 bytes are never "
        "written by this CTA (the written bytes come from PTX lines "+(writers.empty()?std::string("none"):writers)+
        "); the tensor-map encoding is undocumented, so a map with uninitialized bytes is not defined");
  }
}
}
void RecoverTensorMaps(ExecutionProgram &program) {
  if (std::none_of(program.function->instructions.begin(),program.function->instructions.end(),
                   [](const auto &i){return i.opcode=="tensormap";})) return;
  using Copy=std::tuple<Scalar,Scalar,Scalar>;
  using Site=std::pair<std::uint32_t,DynamicKey>; // a warp occurrence of a copy
  using Location=std::pair<std::string,Integer>;
  auto &maps=program.config.tma_descriptors;
  // Every version is a map of its own; superseded only steers the executor's lookups.
  for (auto &map : maps) map.erase("superseded");
  std::map<Site,std::map<std::uint32_t,Copy>> copies;
  std::map<Site,std::pair<Location,std::string>> writes; // each publishing copy's location and version
  std::map<Location,std::vector<Site>> writers;
  std::map<Location,std::uint32_t> global_maps;  // tensor maps patched in global memory: first replace line
  for (const auto &lane : program.lane_traces) {
    std::map<Integer,TensorMapFields> fields;
    for (std::size_t index=0;index<lane.instructions.size();++index) {
      const auto &metadata=detail::ExecutionStorage::Metadata(lane.instructions,index);
      const auto &i=program.function->instructions[metadata.instruction_id()];
      if (i.opcode!="tensormap") continue;
      const auto event=detail::ExecutionStorage::Read(lane.instructions,index);
      const auto ops=OperandTexts(*program.module,i);
      auto value=[&](std::size_t k){return Operand(program,event,ops.at(k));};
      if (Has(i,"replace") && Has(i,"tile") && Has(i,"global")) {
        // A tensor map patched in global memory (not modeled): its location, for the initialized-bytes check below.
        const auto location=value(0);
        if (const auto *pointer=std::get_if<AllocationPointer>(&location))
          global_maps.emplace(Location{pointer->resource,pointer->offset},i.line);
        else Fail("runtime tensor map shared address unresolved");
        continue;
      }
      if (Has(i,"replace") && Has(i,"tile")) {
        const auto address=ScalarInteger(value(0));
        if (!address || i.modifiers.size()<3) Fail("runtime tensor map shared address unresolved");
        std::optional<std::int64_t> ordinal;
        if (ops.size()==3) ordinal=Unsigned(ScalarInteger(value(1)).value_or(Integer(-1)),"tensor map ordinal",4);
        ApplyTensorMapReplace(fields[*address],i,ordinal,TensorMapReplaceHasValue(i)?value(ops.size()-1):Scalar{});
      } else if (Has(i,"cp_fenceproxy")) {
        const auto destination=value(0), source=value(1), size=value(2);
        copies[{lane.warp_id,event.Key()}][lane.lane_id]={source,destination,size};
        const auto address=ScalarInteger(source);
        if (!address || !fields.contains(*address)) continue;
        const auto *pointer=std::get_if<AllocationPointer>(&destination);
        if (!pointer) Fail("runtime tensor map destination has no allocation");
        auto decoded=DecodeTensorMap(fields.at(*address),*pointer);
        const auto &location=decoded.at("allocation_location");
        std::optional<nlohmann::json> initial;
        bool executed=false;
        for (auto it=maps.begin();it!=maps.end();++it) {
          if (it.value().value("allocation_location",nlohmann::json())!=location) continue;
          executed|=it.key().starts_with("executed.");
          if (!it.value().contains("initial_descriptor")) continue;
          if (initial && *initial!=it.value().at("initial_descriptor"))
            Fail("runtime tensor map versions start from different descriptors");
          initial=it.value().at("initial_descriptor");
        }
        if (initial) decoded["initial_descriptor"]=*initial;
        std::string version;
        for (auto it=maps.begin();it!=maps.end() && version.empty();++it)
          if (it.value()==decoded) version=it.key();
        if (version.empty()) {
          // The executor's copies, when it ran the shared-control runtime, are the reference.
          if (executed) Fail("runtime tensor map recovered from a thread differs from the executed copies");
          version="runtime."+std::to_string(maps.size());
          maps[version]=decoded;
        }
        const Site site{lane.warp_id,event.Key()};
        const auto [found,added]=writes.try_emplace(site,Location{pointer->resource,pointer->offset},version);
        if (!added && found->second.second!=version) Fail("tensor map copy publishes different versions");
        if (added) writers[found->second.first].push_back(site);
      }
    }
  }
  if (!global_maps.empty()) {
    CheckGlobalTensorMaps(program,global_maps);
    Fail("runtime tensor map shared address unresolved");  // global tensor maps are not modeled
  }
  for (const auto &[key,lanes] : copies) {
    (void)key;
    if (lanes.size()!=32) Fail("tensor map copy requires all 32 lanes");
    const auto &first=lanes.begin()->second;
    for (unsigned lane=0;lane<32;++lane)
      if (!lanes.contains(lane) || lanes.at(lane)!=first) Fail("tensor map copy requires identical operands");
    if (!ScalarInteger(std::get<0>(first)) || !std::holds_alternative<AllocationPointer>(std::get<1>(first)) ||
        ScalarInteger(std::get<2>(first))!=Integer(128)) Fail("tensor map copy has invalid operands or size");
  }
  // A TMA read of a written location reads the last copy to it in its own thread (the copy is
  // warp-aligned, so it is in every lane's trace), else the location's only copy. The lowering's
  // read-from orders and the race check validate that choice.
  auto &reads=program.tensor_map_reads.emplace();
  if (writes.empty()) return;
  for (const auto &lane : program.lane_traces) {
    std::map<Location,Site> last;
    for (std::size_t index=0;index<lane.instructions.size();++index) {
      const auto &metadata=detail::ExecutionStorage::Metadata(lane.instructions,index);
      const auto &i=program.function->instructions[metadata.instruction_id()];
      const bool copy=i.opcode=="tensormap" && Has(i,"cp_fenceproxy");
      const bool store=i.semantics.operation=="tma_bulk_tensor";
      if (!copy && !store && i.semantics.operation!="tma_load_complete_tx") continue;
      const auto event=detail::ExecutionStorage::Read(lane.instructions,index);
      if (copy) {
        if (const auto found=writes.find({lane.warp_id,event.Key()});found!=writes.end())
          last[found->second.first]=found->first;
        continue;
      }
      auto text=Trim(OperandTexts(*program.module,i).at(store?0:1));
      if (text.starts_with('[')) text.erase(0,1);
      const auto value=Operand(program,event,text.substr(0,text.find(',')));
      const auto *pointer=std::get_if<AllocationPointer>(&value);
      if (!pointer) continue;
      const Location location{pointer->resource,pointer->offset};
      const auto written=writers.find(location);
      if (written==writers.end()) continue;
      Site write;
      if (const auto own=last.find(location);own!=last.end()) write=own->second;
      else if (written->second.size()==1) write=written->second.front();
      else Fail("a rewritten tensor map is read by a thread that did not write it");
      reads[{lane.warp_id*32+lane.lane_id,event.Key()}]={write.first,write.second,writes.at(write).second};
    }
  }
}
}
