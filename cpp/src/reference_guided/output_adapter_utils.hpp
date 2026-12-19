#pragma once
#include "input.hpp"
#include "sentryward/scalar_fold/output_family.h"

namespace rg::output_alignment_detail {
inline J edgeJson(const Edge& e) {
  J j={{"node",e.node}};
  if(!e.conversion.empty())j["conversion"]=e.conversion;
  if(!e.converted_type.empty())j["converted_type"]=e.converted_type;
  if(!e.pointer_provenance.empty())j["pointer_provenance"]=e.pointer_provenance;
  return j;
}
inline J outputTensors(const J& mapping) {
  const auto& outputs=mapping.at("outputs");
  return outputs.value("kind","")=="dense_tensor"?J::array({outputs}):outputs.at("tensors");
}
// A binding output tensor's per-element uncompared region: "uncompared" is a list of
// boxes {"start": [...], "stop": [...]} in the tensor's own coordinates (one entry per axis of "shape",
// start < stop <= shape). Elements inside a box are not compared: the kernel's stores to them are not
// projected and the reference's values there are not read. Every other element is compared. Empty
// when the field is absent. A malformed box is an input error (invalid_input). O(boxes x rank).
inline std::vector<sentryward::scalar_fold::CoordinateBox> uncomparedBoxes(const J& m) {
  std::vector<sentryward::scalar_fold::CoordinateBox> boxes;
  if(!m.contains("uncompared"))return boxes;
  const auto& list=m.at("uncompared");
  const auto bad=[&](const std::string& why){
    return InvalidInput("invalid per-element uncompared region of an output tensor: "+why,"invalid_uncompared_region",
                        J{{"left_allocation",m.value("left_allocation",J())},{"uncompared",list}});};
  if(!list.is_array() || list.empty())throw bad("\"uncompared\" must be a nonempty list of boxes");
  const auto shape=m.at("shape").get<std::vector<uint64_t>>();
  for(const auto& b:list) {
    if(!b.is_object() || b.size()!=2 || !b.contains("start") || !b.contains("stop") ||
       !b.at("start").is_array() || !b.at("stop").is_array())throw bad("a box is {\"start\": [...], \"stop\": [...]}");
    sentryward::scalar_fold::CoordinateBox box;
    for(const auto& x:b.at("start")){if(!x.is_number_unsigned())throw bad("box coordinates are unsigned integers");box.start.push_back(x.get<uint64_t>());}
    for(const auto& x:b.at("stop")){if(!x.is_number_unsigned())throw bad("box coordinates are unsigned integers");box.stop.push_back(x.get<uint64_t>());}
    if(box.start.size()!=shape.size() || box.stop.size()!=shape.size())throw bad("a box has one entry per tensor axis");
    for(std::size_t i=0;i<shape.size();++i)
      if(box.start[i]>=box.stop[i] || box.stop[i]>shape[i])throw bad("a box needs start < stop <= shape on every axis");
    boxes.push_back(std::move(box));
  }
  return boxes;
}
} // namespace rg::output_alignment_detail
