#pragma once
#include "execution.h"
#include <map>

namespace sentryward::frontend::ptx {
using TensorMapFields = std::map<std::pair<std::string,std::optional<std::int64_t>>,Scalar>;
nlohmann::json DecodeTensorMap(const TensorMapFields &,const AllocationPointer &);
nlohmann::json ResolveTensorMap(const nlohmann::json &,unsigned rank);
// Applies one tensormap.replace.tile instruction (PTX ISA 9.7.10.29) to `fields`: .<field> writes
// {field, ordinal} = value; the allocation class (field "alloc_class": 1 large, 0 small) is set by
// .alloc_large / .alloc_small (alone or with .global_address); a .global_address replace without a
// class qualifier sets it to small when the fields already hold a class (an unset class stays
// unset, as before PTX ISA 9.5); .alloc_same keeps it.
void ApplyTensorMapReplace(TensorMapFields &fields,const Instruction &,std::optional<std::int64_t> ordinal,Scalar value);
// Whether the replace form carries a new value operand (every form but .tile.<alloc_class>).
bool TensorMapReplaceHasValue(const Instruction &);
// The input's device template (tma_descriptors device_template_hex) whose 128 bytes equal the
// little-endian integer `bytes`, as an initial descriptor; nothing for any other value.
std::optional<nlohmann::json> MatchTensorMapTemplate(const nlohmann::json &fixed_input,const Scalar &bytes);
void PublishTensorMap(nlohmann::json &,const nlohmann::json &);
void RecoverTensorMaps(ExecutionProgram &);
}
