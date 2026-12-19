#pragma once
// Exact values of a verified fixed read-only input, as premises of a comparison context.
#include "sentryward/reference_guided/base.h"
#include <cstddef>
#include <filesystem>
#include <string>

namespace rg {
struct EquivalenceContext;
namespace fixed_input {
// The parsed metadata file and, in `hash`, the lowercase hex SHA-256 of its bytes. `contents`: the
// file's bytes, null when it cannot be opened. Throws Unsupported.
J metadata(const std::filesystem::path &path,const std::string *contents,std::string &hash);
// Sets context.fixed_inputs to the verified fixed elements of `input`: decode against `provenance`
// when given, else decode_binding (which sets `provenance_hash` from the mapping's provenance).
// Each element's reason names both hashes. Returns the element count. Throws Unsupported.
std::size_t bind(EquivalenceContext &context,const J &input,const J &report,const J *provenance,
                 const J &mapping,const std::string &input_hash,std::string &provenance_hash);
} // namespace fixed_input
} // namespace rg
