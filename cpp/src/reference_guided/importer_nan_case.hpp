#pragma once
#include "importer.hpp"
#include <regex>

namespace rg {

// The NaN indicator of the scale byte at `offset` of raw input `raw`: an opaque function of
// that storage byte with values in {0, 1}, 1 exactly when the byte is its format's NaN code
// (E8M0: 255; UE4M3/E4M3: low seven bits 127, OCP MX / PTX ISA e4m3 and ue4m3 formats). The
// object's format is fixed by the split (one format per object), so equal atoms mean the same
// test. Both sides intern the byte as the importer does (readbits of 8 bits), so the same input
// byte gives the same atom. O(1).
inline auto Importer::nan_flag(const std::string &raw, Id offset) -> Id {
  const Id byte = arena.intern("readbits", {offset}, {Q(8)}, raw, {true, false, true}, std::pair(Q(0), Q(255)));
  ++arena.stats["nan_case_decode_sites"];
  const char *op = nan_format(raw) == "e4m3" ? "e4m3_nan_flag" : "e8m0_nan_flag";
  return arena.intern(op, {byte}, {}, "", {true, false, true}, std::pair(Q(0), Q(1)));
}

// A count passes through an edge only along conversions between floating formats, which keep
// NaN (PTX ISA cvt and IEEE 754: a NaN operand converts to a NaN). A saturating conversion, a
// bitcast or a conversion to an integer type does not, and is refused. One exception is a decode
// site: a bitcast of 8 integer bits to E4M3, after integer-to-integer steps only, whose bits are by
// exact transport a storage byte of an object the E4M3 NaN case split covers (the importer's raw E4M3
// byte rule, typed_e4m3_byte) decodes that byte, NaN exactly at its NaN code, and adds that byte's NaN
// flag (an object outside the counted set adds nothing, as its typed reads do). The integer bits before
// it carry no decode, and the steps after it must keep NaN as above. At an output edge (`output`), a last
// step Bitcast(F -> bW / uW) of a floating format F of width W also keeps the count: it stores the value's
// own encoding (a NaN stays a NaN pattern of F), which the output comparison reads back as F (the importer's
// floatbits). O(conversion steps), plus the import of the edge's source value for a site.
inline auto Importer::nan_edge(Id count, const Edge &e, const Env &env, bool output) -> Id {
  if (e.conversion.empty()) return count;
  // A conversion that constructs a scale value decodes outside the recognized sites.
  if (e.conversion.find("-> e8m0)") != std::string::npos || e.conversion.find("-> ue8m0)") != std::string::npos ||
      e.conversion.find("-> ue4m3)") != std::string::npos)
    throw Unsupported("NaN case: a scale value built by the conversion " + e.conversion,
                      "nan_case_operation_unsupported", {{"conversion", e.conversion}});
  static const std::regex step(R"(\s*(Convert|NumericInterpretation|Bitcast)([^()]*)\(\s*([a-z0-9]+)\s*->\s*([a-z0-9]+)\s*\)\s*)");
  std::vector<std::string> parts;
  {
    std::stringstream stream(e.conversion);
    for (std::string part; std::getline(stream, part, ';');) parts.push_back(part);
  }
  // The decode site: a step that bitcasts 8 integer bits to E4M3, after integer-to-integer steps only (the
  // importer's edge conversion of the source's integer bits gives the byte).
  size_t first = 0;
  if (nan_case_objects && e.conversion.find("-> e4m3)") != std::string::npos) {
    std::smatch m;
    size_t j = 0;
    std::string prefix;
    for (; j < parts.size(); ++j) {
      if (!std::regex_match(parts[j], m, step)) break;
      if (floating(m[3]) || floating(m[4])) break;
      prefix += (j ? ";" : "") + parts[j];
    }
    if (j < parts.size() && std::regex_match(parts[j], m, step) && m[1] == "Bitcast" &&
        m[2].str().find_first_not_of(' ') == std::string::npos && !floating(m[3]) && width(m[3]) == 8 &&
        m[4] == "e4m3") {
      const Id decoded = cast(edge_conversion(import(e.node, env), prefix, false), m[3], "e4m3", true);
      const auto site = scale_byte_sites.find(decoded);
      if (site == scale_byte_sites.end() && reads_nan_object(decoded, "e4m3"))
        throw Unsupported("NaN case: an E4M3 value of split-object bytes that is not one decoded storage byte",
                          "nan_case_operation_unsupported", {{"conversion", e.conversion}});
      if (site != scale_byte_sites.end()) {
        if (count != arena.zero) throw Unsupported("NaN case: a decode of bits that carry a decode", "nan_case_operation_unsupported",
                                               {{"conversion", e.conversion}});
        const auto [raw, offset] = site->second;
        if (nan_counted(raw)) count = nan_flag(raw, offset);
        first = j + 1;
        ++arena.stats["nan_case_raw_e4m3_sites"];
      }
    }
  }
  if (count == arena.zero) return count;
  for (size_t j = first; j < parts.size(); ++j) {
    std::smatch m;
    if (output && j + 1 == parts.size() && std::regex_match(parts[j], m, step) && m[1] == "Bitcast" &&
        m[2].str().find_first_not_of(' ') == std::string::npos && floating(m[3]) &&
        (m[4].str().starts_with("b") || m[4].str().starts_with("u")) && width(m[3]) == width(m[4])) {
      ++arena.stats["nan_case_output_encodings"];
      continue;
    }
    if (!std::regex_match(parts[j], m, step) || m[1] == "Bitcast" || m[2].str().find("satur") != std::string::npos ||
        !floating(m[3]) || !floating(m[4]))
      throw Unsupported("NaN case: a possibly NaN value passes the conversion " + e.conversion,
                        "nan_case_operation_unsupported", {{"conversion", e.conversion}});
  }
  return count;
}

// Whether `value` reads a storage byte (readbits) of an object the split covers in `format`: a walk of its
// Arena DAG (each node once, at most 4096 nodes; a larger DAG counts as reading one, so the caller refuses).
inline auto Importer::reads_nan_object(Id value, const std::string &format) -> bool {
  std::vector<Id> todo{value};
  std::unordered_set<Id> seen;
  while (!todo.empty()) {
    const Id id = todo.back();
    todo.pop_back();
    if (!seen.insert(id).second) continue;
    if (seen.size() > 4096) return true;
    const auto &node = arena.nodes[id];
    if (node.op == "readbits" && nan_format(node.tag) == format) return true;
    todo.insert(todo.end(), node.args.begin(), node.args.end());
  }
  return false;
}

// The number of scale decodes of a NaN code that raw node `raw` evaluates under `env`, as an Arena
// expression over e8m0_nan_flag / e4m3_nan_flag atoms. Decodes (sites): a typed E8M0 (UE4M3) input
// read (the kernel's scale operand) and the reference idiom Select(byte == 255, NaN, x) (E4M3:
// Select((byte & 127) == 127, NaN, x)), a finite_scale_guard whose selected arm is a NaN constant.
// Propagation: the floating arithmetic below and Sum Folds add their operands' counts (a NaN operand
// gives a NaN result); a Select adds the count of the chosen arm and needs a condition without decodes. Any other operation on a value with a
// decode is refused (nan_case_operation_unsupported): a comparison, maximum, integer or bit
// operation can drop a NaN. A node without a decode of these objects counts 0.
// Memoized per (node, environment), like the import; O(imported nodes).
inline auto Importer::nan_count(Id raw, const Env &env, unsigned depth) -> Id {
  if (depth > 100000) throw Unsupported("NaN case: expression depth limit", "nan_case_operation_unsupported", J::object());
  auto k = key(raw, env);
  if (auto found = nan_counts.find(k); found != nan_counts.end()) return found->second;
  const auto &n = raw_nodes[raw];
  const auto refuse = [&](const std::string &what) -> Id {
    throw Unsupported("NaN case: " + what + " (" + n.kind + " " + n.name + ")", "nan_case_operation_unsupported",
                      {{"kind", n.kind}, {"operation", n.name}, {"type", n.type}});
  };
  const auto value = [&](const Edge &e) { return edge(import(e.node, env), e); };
  Id result = arena.zero;
  // The typed scale read of the kernel: E8M0 for an E8M0 object, UE4M3 for an E4M3 object.
  const auto scale_type = [](const std::string &type, const std::string &format) {
    return format == "e8m0" ? type == "e8m0" || type == "ue8m0" : format == "e4m3" && type == "ue4m3";
  };
  if ((n.kind == "InputValue" || n.kind == "InitialCell") && nan_case_object(n.name) &&
      scale_type(n.type, nan_format(n.name))) {
    if (n.operands.size() != 1) refuse("malformed scale read");
    if (nan_counted(n.name)) result = nan_flag(n.name, value(n.operands[0]));
  } else if (n.kind == "Operation" && n.name == "ExtractBits" &&
             (n.type == "e8m0" || n.type == "ue8m0" || (n.type == "e4m3" && nan_case_objects))) {
    // A raw-byte scale (a block-scaled MMA's scale operand ExtractBits(word, 8 k) read as UE8M0, or a byte
    // lane read as E4M3) is a decode site when its value is the decode of one storage byte of an object the
    // split covers in that format (premise_scale_byte through typed_e8m0_input / typed_e4m3_byte, recorded in
    // scale_byte_sites): NaN exactly at its NaN code. Its operands are integer bits and carry no decode. An
    // E8M0 value of any other form is refused as below; an E4M3 lane of any other form is refused when it
    // reads a byte of an object the E4M3 split covers (a decode that is not one site), else it decodes
    // nothing counted (an opaque typed read of another object).
    const std::string format = n.type == "e4m3" ? "e4m3" : "e8m0";
    const Id value = import(raw, env);
    for (const auto &e : n.operands)
      if (nan_edge(nan_count(e.node, env, depth + 1), e, env) != arena.zero) refuse("a scale byte computed from a decode");
    const auto site = scale_byte_sites.find(value);
    if (site != scale_byte_sites.end() && nan_format(site->second.first) == format) {
      const auto [object, offset] = site->second;
      if (nan_counted(object)) result = nan_flag(object, offset);
      ++arena.stats["nan_case_raw_" + format + "_sites"];
    } else if (format == "e8m0") {
      refuse("a scale value outside a typed input read of its split format");
    } else if (reads_nan_object(value, format)) {
      refuse("an E4M3 value of split-object bytes that is not one decoded storage byte");
    }
  } else if ((n.type == "e8m0" || n.type == "ue8m0" || n.type == "ue4m3") &&
             ((n.kind != "InputValue" && n.kind != "InitialCell") || nan_case_object(n.name))) {
    refuse("a scale value outside a typed input read of its split format");
  } else if (n.kind == "Select" || (n.kind == "Operation" && n.name == "Select")) {
    if (n.operands.size() != 3) refuse("malformed Select");
    if (auto guard = finite_scale_guard(n); guard && nan_case_object(raw_nodes.at(guard->first).name) &&
        guard->second == nan_format(raw_nodes.at(guard->first).name)) {
      const auto &chosen = n.operands[1], &other = n.operands[2];
      const auto &arm = raw_nodes.at(chosen.node);
      if (arm.kind != "Constant" || !floating(arm.type) || (arm.name != "nan" && arm.name != "NaN" && arm.name != "-nan"))
        refuse("the NaN-code arm of a scale guard is not a NaN constant");
      const auto &byte = raw_nodes.at(guard->first);
      const Id rest = nan_edge(nan_count(other.node, env, depth + 1), other, env);
      if (!nan_counted(byte.name)) {
        // Another object's decode: at byte 255 its NaN arm is chosen and the other arm (with its
        // decodes of the counted object) is not evaluated.
        if (rest != arena.zero) result = arena.mul({arena.sub(arena.one, nan_flag(byte.name, value(byte.operands.at(0)))), rest});
      } else {
        const Id flag = nan_flag(byte.name, value(byte.operands.at(0)));
        // byte == 255: the NaN arm (one decode); otherwise the other arm's own count.
        result = rest == arena.zero ? flag : arena.add({flag, arena.mul({arena.sub(arena.one, flag), rest})});
      }
    } else {
      if (nan_count(n.operands[0].node, env, depth + 1) != arena.zero) refuse("a Select condition reads a possibly NaN value");
      const Id yes = nan_edge(nan_count(n.operands[1].node, env, depth + 1), n.operands[1], env);
      const Id no = nan_edge(nan_count(n.operands[2].node, env, depth + 1), n.operands[2], env);
      if (yes != arena.zero || no != arena.zero) result = yes == no ? yes : arena.select(value(n.operands[0]), yes, no);
    }
  } else if (n.kind == "Fold") {
    if (Q(n.count) == 0) result = nan_edge(nan_count(n.operands.at(0).node, env, depth + 1), n.operands.at(0), env);
    else {
      Env body = env;
      body[n.level] = occurrence_binder(raw, env);
      const Id initial = nan_edge(nan_count(n.operands.at(0).node, env, depth + 1), n.operands.at(0), env);
      const Id element = nan_edge(nan_count(n.operands.at(1).node, body, depth + 1), n.operands.at(1), body);
      if (element != arena.zero && n.reducer != "Sum") refuse("a Max or Min Fold drops a NaN operand");
      if (element == arena.zero) result = initial;
      else {
        const Id var = body.at(n.level);
        result = arena.intern("fold", {initial, element}, {Q(var), Q(n.count)}, "Sum",
                          arena.fold_facts(initial, element, Q(n.count), false, var));
      }
    }
  } else if (!n.operands.empty()) {
    std::vector<Id> counts;
    for (const auto &e : n.operands)
      if (Id c = nan_edge(nan_count(e.node, env, depth + 1), e, env); c != arena.zero) counts.push_back(c);
    if (!counts.empty()) {
      // IEEE 754 arithmetic on a NaN operand gives NaN (PTX ISA: add, sub, mul, fma, div, ex2,
      // lg2, sqrt, rsqrt, rcp, neg and abs keep NaN).
      static const std::set<std::string> propagating{"Add", "Subtract", "Multiply", "Fma", "Divide", "Negate",
          "Exp2", "Exp", "Log2", "Log", "Sqrt", "Rsqrt", "Reciprocal", "Abs", "PtxMultiplyAdd"};
      if (n.kind != "Operation" || !propagating.contains(n.name) || !floating(n.type))
        refuse("this operation may not propagate a NaN operand");
      result = arena.add(counts);
    }
  }
  nan_counts.emplace(std::move(k), result);
  return result;
}

// The decode count of an output family's element (the family body and its edge conversion);
// packed outputs carry no counts (refused when one would). O(imported nodes).
inline auto Importer::nan_family(const J &f) -> Id {
  Env env = family_environment(f, std::nullopt);
  // Output coordinates are integers: a decode there would be outside the counted forms.
  if (f.contains("coordinate_bindings"))
    for (const auto &binding : f.at("coordinate_bindings")) {
      Env outer;
      for (size_t i = 0; i < f["shape"].size(); ++i) {
        const Q extent = jq(f["shape"][i]);
        outer[Id(i)] = extent == 1 ? arena.zero : arena.var("output:" + std::to_string(i), 0, extent - Q(1));
      }
      if (nan_count(input_id(binding.at("node")), outer) != arena.zero)
        throw Unsupported("NaN case: a scale decode in an output coordinate", "nan_case_operation_unsupported", J::object());
    }
  const Edge body(f["body"]);
  if (packed_output(f["body"], env)) {
    if (nan_count(body.node, env) != arena.zero) throw Unsupported("NaN case: packed output", "nan_case_operation_unsupported", J::object());
    return arena.zero;
  }
  return nan_edge(nan_count(body.node, env), body, env, true);
}

} // namespace rg
