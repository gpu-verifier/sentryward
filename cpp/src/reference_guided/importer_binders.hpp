#pragma once
#include "importer.hpp"

namespace rg {

inline auto Importer::fp4_reference_candidate(const RawNode &n) const -> bool {
  auto operation=[](const RawNode &x,const char *name,size_t arity) {
    return x.kind=="Operation" && x.name==name && x.operands.size()==arity &&
           std::all_of(x.operands.begin(),x.operands.end(),
                       [](const Edge &e){return e.conversion.empty();});
  };
  auto constant=[&](Id id,const char *value) {
    const auto &x=raw_nodes[id];
    return x.kind=="Constant" && x.type=="u8" && x.name==value;
  };
  // Actual reference boundary: sign ? -magnitude : magnitude. The sign
  // comes from payload & 8, and magnitude is itself a Select. Wrong scales,
  // mantissas or sign sources still reach (and fail) the exact local proof.
  if(n.type!="f32" || !operation(n,"Select",3))return false;
  const auto &condition=raw_nodes[n.operands[0].node],&negative=raw_nodes[n.operands[1].node];
  const auto &magnitude=raw_nodes[n.operands[2].node];
  if(!operation(condition,"NotEqual",2) || !operation(negative,"Negate",1) ||
     negative.operands[0].node!=n.operands[2].node || !operation(magnitude,"Select",3))return false;
  for(unsigned j=0;j<2;++j) {
    if(!constant(condition.operands[j].node,"0"))continue;
    const auto &mask=raw_nodes[condition.operands[1-j].node];
    if(operation(mask,"BitAnd",2) &&
       (constant(mask.operands[0].node,"8") || constant(mask.operands[1].node,"8")))return true;
  }
  return false;
}

// Fills k with the memo key [i, env[v] for each free level v of i]; the hot
// import() loop reuses its buffers instead of allocating a key per probe.
inline auto Importer::key(std::vector<Id> &k, Id i, const Env &env) const -> std::span<const Id> {
  if (i >= raw_nodes.size())
    throw Unsupported("raw node reference outside input DAG");
  k.assign(1, i);
  for (Id v : free[i]) {
    auto it = env.find(v);
    if (it == env.end())
      throw Unsupported("unbound index level " + std::to_string(v));
    k.push_back(it->second);
  }
  return k;
}

inline auto Importer::key(Id i, const Env &env) const -> std::vector<Id> {
  std::vector<Id> k;
  k.reserve(1 + (i < raw_nodes.size() ? free[i].size() : 0));
  key(k, i, env);
  return k;
}

// Beside the ordinary raw-id/projected-free-environment memo key above,
// a separate, bounded alpha-binder bank makes shared raw producers reusable
// across sibling Folds and scope-independent copies. Use exactly the free
// environment already computed for this Fold (including its seed): unused
// enclosing levels cannot affect its value, and its bound raw level is only
// a local name. The body is still imported with that original level bound.
// Nested-body and shadowed-level
// cases below keep their original binders to avoid capturing a cached Fold.
inline auto Importer::fold_binder(Id raw, const Env &env) -> Id {
  const auto &n = raw_nodes[raw];
  auto original = [&]() {
    std::string label = side + ":binder:" + std::to_string(raw);
    for (auto [v, x] : env)
      label += ":" + std::to_string(v) + "=" + std::to_string(x);
    return arena.var(label, 0, Q(n.count) - Q(1));
  };
  // Closed raw Folds may already be memoized outside the present lexical
  // scope. Do not alpha-share an outer binder across any nested Fold, or a
  // shadowed level, because the cached inner binder cannot then be renamed.
  if (raw_has_fold[n.operands[1].node]) {
    ++arena.stats["importer_scope_nested_body_fallbacks"];
    return original();
  }
  if (env.contains(n.level)) {
    ++arena.stats["importer_scope_shadow_fallbacks"];
    return original();
  }
  if (env.size() > scope_environment_limit) {
    ++arena.stats["importer_scope_environment_fallbacks"];
    return original();
  }
  ++arena.stats["importer_scope_leaf_lookups"];
  std::vector<Id> scope;
  scope.reserve(2 + 2 * free[raw].size());
  scope.push_back(Id(n.count));
  scope.push_back(Id(n.count >> 32));
  for (Id level : free[raw]) {
    const auto binding = env.find(level);
    if (binding == env.end()) throw Unsupported("unbound index level " + std::to_string(level));
    Id value = binding->second;
    scope.push_back(level);
    scope.push_back(value);
  }
  auto found = sibling_binders.find(scope);
  if (found != sibling_binders.end()) {
    if (found->second == invalid) return original();
    // Check expressions, not only IDs: an outer coordinate may itself use
    // the candidate variable. Existing Arena nodes and their free sets are
    // immutable, so a rejected key stays rejected on the ready frame too.
    // The semantic key drops unused levels, but an admitted binder must
    // still be distinct from every active enclosing coordinate. Keep this
    // stronger hygiene check even when an outer level is unused here.
    for (auto [level, value] : env) {
      (void)level;
      if (arena.depends(value, found->second)) {
        found->second = invalid;
        ++arena.stats["importer_scope_capture_fallbacks"];
        return original();
      }
    }
    ++arena.stats["importer_scope_binder_hits"];
    return found->second;
  }
  if (sibling_binders.size() >= scope_binder_limit) {
    ++arena.stats["importer_scope_budget_fallbacks"];
    return original();
  }
  if (scope_binder_bank == 0)
    scope_binder_bank = ++arena.stats["importer_scope_banks"];
  std::string label = side + ":shared-binder:" +
      std::to_string(scope_binder_bank) + ":" +
      std::to_string(++scope_binder_serial);
  const size_t before = arena.nodes.size();
  Id binder = arena.var(label, 0, Q(n.count) - Q(1));
  // Only a fresh Arena variable is admitted; hence it cannot occur free in
  // any existing environment expression. Memorize a collision decline so
  // the import scheduler's initial and ready frames use the same choice.
  if (binder < before) {
    sibling_binders.emplace(std::move(scope), invalid);
    ++arena.stats["importer_scope_name_collision_fallbacks"];
    return original();
  }
  sibling_binders.emplace(std::move(scope), binder);
  ++arena.stats["importer_scope_binders_created"];
  return binder;
}

inline auto Importer::occurrence_binder(Id raw, const Env &env) -> Id {
  const auto &n = raw_nodes[raw];
  if (auto it = occurrence_binders.find({n.level, n.count});
      it != occurrence_binders.end() && !env.contains(n.level) && !raw_has_fold[n.operands[1].node]) {
    const bool captured = std::any_of(env.begin(), env.end(),
        [&](const auto &binding) { return arena.depends(binding.second, it->second); });
    if (!captured) {
      ++arena.stats["importer_occurrence_binder_hits"];
      return it->second;
    }
    ++arena.stats["importer_occurrence_capture_fallbacks"];
  }
  const Id binder = fold_binder(raw, env);
  if (arena.nodes[binder].tag.starts_with(side + ":shared-binder:"))
    occurrence_binders.try_emplace(std::pair(n.level, n.count), binder);
  return binder;
}

inline auto Importer::unsigned_word(const std::string &t) -> bool {
  return t.size() > 1 && (t[0] == 'u' || t[0] == 'b') &&
         std::all_of(t.begin() + 1, t.end(), [](char c) {
           return c >= '0' && c <= '9';
         });
}

inline auto Importer::pack_constant(const Edge &e) -> unsigned {
  const auto &n = raw_nodes.at(e.node);
  if (!e.conversion.empty() || n.kind != "Constant")
    throw Unsupported("output packing requires constant selector/shift");
  Q q = decimal(n.name);
  if (q.denominator() != 1 || q < 0 || q > Q(Z(4294967295u)))
    throw Unsupported("output packing constant out of range");
  return q.numerator().convert_to<unsigned>();
}

inline auto Importer::packed_edge(const Edge &e, unsigned depth) -> Packed {
  if (sentryward::work_bounds::DeeperThan(depth, 64u))
    throw Unsupported("output packing depth limit");
  // Only this exact encoding is recognized; arbitrary saturating arithmetic
  // and conversions retain the ordinary importer rejection.
  // The quantized scalar may be an f32, f16 or bf16 value (cvt.rn.satfinite.e4m3x2.f32 / .f16x2):
  // under ideal_real each is its real value, quantized by the same clamp (packed_output).
  static const std::regex quant(
      R"(\s*Convert rounding=nearest-even saturate_finite \((f32|f16|bf16) -> e4m3\); Bitcast\(e4m3 -> u8\); Convert \(u8 -> u16\)\s*)");
  // Rule (zero filler): a zero constant (not -0.0) through Bitcasts and Converts among integer, IEEE and
  // E4M3/E5M2 types is zero bits in every one of them (+0.0 converts to +0.0, whose encoding is
  // zero; e.g. the unused half of cvt.rn.satfinite.e4m3x2.f32 d, x, 0.0), checked before the
  // quantized-scalar forms. E8M0 and other formats without a zero encoding are excluded.
  // O(conversion parts).
  if (const auto &c = raw_nodes.at(e.node); c.kind == "Constant" && !e.conversion.empty() && !c.name.starts_with("-") &&
                                    decimal(c.name) == 0) {
    static const std::regex part_re(R"(\s*(Bitcast|Convert)[^();]*\(\s*([a-z0-9]+)\s*->\s*([a-z0-9]+)\s*\)\s*)");
    static const std::regex zero_type(R"((b|u|s)(8|16|32|64)|f16|bf16|f32|f64|e4m3|e5m2)");
    std::stringstream stream(e.conversion);
    std::string part, type = c.type;
    bool zero = std::regex_match(type, zero_type);
    while (zero && std::getline(stream, part, ';')) {
      std::smatch m;
      zero = std::regex_match(part, m, part_re) && m[2] == type && std::regex_match(std::string(m[3]), zero_type);
      if (zero) type = m[3];
    }
    if (zero && width(type) % 8 == 0 && (type.starts_with("u") || type.starts_with("b"))) {
      ++arena.stats["output_packed_zero_fillers"];
      return Packed(width(type) / 8, invalid);
    }
  }
  if (std::smatch m; std::regex_match(e.conversion, m, quant)) {
    if (raw_nodes.at(e.node).type != std::string(m[1]))
      throw Unsupported("output quantization source type mismatch");
    return {e.node, invalid};
  }
  // The same encoding of a 32-bit word read as f32 (e.g. a bf16 lane widened by a shift or a
  // high-half mask): the quantized scalar is that bitcast, imported by packed_output. Exact.
  static const std::regex word_quant(
      R"(\s*Bitcast\s*\(\s*(b32|u32)\s*->\s*f32\s*\)\s*;\s*Convert rounding=nearest-even saturate_finite \(f32 -> e4m3\); Bitcast\(e4m3 -> u8\); Convert \(u8 -> u16\)\s*)");
  if (std::smatch m; std::regex_match(e.conversion, m, word_quant)) {
    if (raw_nodes.at(e.node).type != std::string(m[1]))
      throw Unsupported("output quantization source type mismatch");
    return {e.node, invalid};
  }
  Packed p = packed_node(e.node, depth + 1);
  static const std::regex cv(
      R"(\s*(Bitcast|Convert)\s*\(\s*([bu][0-9]+)\s*->\s*([bu][0-9]+)\s*\)\s*)");
  std::stringstream stream(e.conversion);
  std::string part;
  while (std::getline(stream, part, ';')) {
    std::smatch m;
    if (!std::regex_match(part, m, cv))
      throw Unsupported("nontransport output packing conversion");
    unsigned sw = width(m[2]), dw = width(m[3]);
    if (sw != p.size() * 8 || dw % 8 ||
        (m[1] == "Bitcast" && sw != dw))
      throw Unsupported("output packing conversion width mismatch");
    p.resize(dw / 8, invalid);
  }
  return p;
}

inline auto Importer::packed_node(Id id, unsigned depth) -> Packed {
  arena.check();
  if (sentryward::work_bounds::DeeperThan(depth, 64u))
    throw Unsupported("output packing depth limit");
  if (auto it = packed_cache.find(id); it != packed_cache.end())
    return it->second;
  const auto &n = raw_nodes.at(id);
  if (!unsigned_word(n.type) || width(n.type) % 8)
    throw Unsupported("nonword output packing node");
  unsigned bytes = width(n.type) / 8;
  Packed p(bytes, invalid);
  const auto &es = n.operands;
  if (n.kind == "Constant" && decimal(n.name) == 0) {
  } else if (n.kind != "Operation" || (!n.attributes.empty() &&
                 !(n.name == "PtxBytePermute" &&
                   n.attributes == "source=b32.b32 source_type=b32") &&
                 !(n.name == "PtxBitInsert" &&
                   ((bytes == 4 && n.attributes == "source=b32.b32 source_type=b32") ||
                    (bytes == 8 && n.attributes == "source=b64.b64 source_type=b64"))))) {
    throw Unsupported("nontransport output packing node");
  } else if ((n.name == "Add" || n.name == "BitOr") && es.size() == 2) {
    // An OR of byte-disjoint words is their sum (rule: byte lane assembly); a byte both sides
    // may set is refused.
    p = packed_edge(es[0], depth + 1);
    auto q = packed_edge(es[1], depth + 1);
    if (p.size() != bytes || q.size() != bytes)
      throw Unsupported("output packing add width mismatch");
    for (unsigned i = 0; i < bytes; ++i) {
      if (p[i] != invalid && q[i] != invalid)
        throw Unsupported("overlapping output packing addition");
      if (q[i] != invalid) p[i] = q[i];
    }
  } else if (n.name == "BitAnd" && es.size() == 2) {
    // A mask whose bytes are each 0x00 or 0xFF keeps or clears whole byte lanes; any other mask
    // is refused. The constant may be either operand. O(bytes).
    const unsigned at = raw_nodes.at(es[1].node).kind == "Constant" ? 1 : 0;
    const auto &mask_node = raw_nodes.at(es[at].node);
    if (!es[at].conversion.empty() || mask_node.kind != "Constant")
      throw Unsupported("output packing mask is not a constant");
    const Q mask = decimal(mask_node.name);
    if (mask.denominator() != 1 || mask < 0 || mask >= Q(pow2(8 * bytes)))
      throw Unsupported("output packing mask out of range");
    auto q = packed_edge(es[1 - at], depth + 1);
    if (q.size() != bytes) throw Unsupported("output packing mask width mismatch");
    Z rest = mask.numerator();
    for (unsigned i = 0; i < bytes; ++i, rest >>= 8) {
      const Z lane = rest & Z(255);
      if (lane == 255) p[i] = q[i];
      else if (lane != 0) throw Unsupported("nonbyte output packing mask");
    }
  } else if (n.name == "ShiftLeft" && es.size() == 2) {
    const unsigned c = pack_constant(es[1]);
    if (c % 8 || c >= bytes * 8) throw Unsupported("nonbyte output packing shift");
    auto q = packed_edge(es[0], depth + 1);
    if (q.size() != bytes) throw Unsupported("output packing shift width mismatch");
    for (unsigned i = c / 8; i < bytes; ++i) p[i] = q[i - c / 8];
  } else if ((n.name == "Multiply" || n.name == "ShiftRight") && es.size() == 2) {
    unsigned shift = 0;
    if (n.name == "Multiply") {
      // A multiplier 2^(8k) (k >= 1) moves whole byte lanes up by k, as a left shift does. The
      // multiplier may exceed 32 bits in a 64-bit word (e.g. hi x 2^32 + lo); bytes moved past the
      // word's width drop out (unsigned arithmetic modulo 2^width). O(1).
      const auto &m = raw_nodes.at(es[1].node);
      if (!es[1].conversion.empty() || m.kind != "Constant")
        throw Unsupported("output packing requires constant selector/shift");
      const Q q = decimal(m.name);
      if (q.denominator() != 1 || q < Q(256) || q >= Q(pow2(64)))
        throw Unsupported("unsupported output packing multiplier");
      const Z c = q.numerator();
      const unsigned k = unsigned(boost::multiprecision::msb(c));
      if (c != pow2(k) || k % 8 != 0)
        throw Unsupported("unsupported output packing multiplier");
      shift = k / 8;
    } else {
      const unsigned c = pack_constant(es[1]);
      if (c % 8 || c >= bytes * 8)
        throw Unsupported("nonbyte output packing shift");
      shift = c / 8;
    }
    auto q = packed_edge(es[0], depth + 1);
    if (q.size() != bytes) throw Unsupported("output packing shift width mismatch");
    for (unsigned i = 0; i < bytes; ++i) {
      if (n.name == "Multiply") {
        if (i >= shift) p[i] = q[i - shift];
      } else if (i + shift < bytes) p[i] = q[i + shift];
    }
  } else if (n.name == "PtxBitInsert" && (bytes == 4 || bytes == 8) && es.size() == 4) {
    // bfi d, a, b, pos, len with constant byte-aligned controls: d is b with its bits
    // [pos, pos + len) replaced by the low len bits of a, bits past the word's width dropped
    // (pos and len are the low 8 bits of their operands; PTX ISA, bfi). Whole byte lanes: lane
    // pos/8 + i takes a's lane i for i < len/8, the other lanes are b's. Exact. O(bytes).
    const unsigned pos = pack_constant(es[2]) & 255, len = pack_constant(es[3]) & 255;
    if (pos % 8 || len % 8) throw Unsupported("nonbyte output packing bit insert");
    auto x = packed_edge(es[0], depth + 1), y = packed_edge(es[1], depth + 1);
    if (x.size() != bytes || y.size() != bytes)
      throw Unsupported("output bit insert width mismatch");
    p = y;
    for (unsigned i = 0; i < len / 8 && pos / 8 + i < bytes; ++i) p[pos / 8 + i] = x[i];
  } else if (n.name == "PtxBytePermute" && bytes == 4 && es.size() == 3) {
    unsigned selector = pack_constant(es[2]);
    auto x = packed_edge(es[0], depth + 1), y = packed_edge(es[1], depth + 1);
    if (x.size() != 4 || y.size() != 4)
      throw Unsupported("output byte permute width mismatch");
    for (unsigned i = 0; i < 4; ++i) {
      unsigned lane = (selector >> (4 * i)) & 15;
      if (lane >= 8) throw Unsupported("output byte permute sign replication");
      p[i] = lane < 4 ? x[lane] : y[lane - 4];
    }
  } else throw Unsupported("nontransport output packing operation");
  packed_cache.emplace(id, p);
  return p;
}

inline auto Importer::packed_output(const J &body, const Env &env) -> std::optional<Id> {
  if (!ideal || mapping.value("output_value_semantics", "") != "ideal_real")
    return {};
  std::string conversion = body.value("conversion", "");
  const std::string suffix = "Bitcast(u8 -> e4m3)";
  if (!conversion.ends_with(suffix)) return {};
  conversion.resize(conversion.size() - suffix.size());
  auto end = conversion.find_last_not_of(" ;\t");
  conversion = end == std::string::npos ? "" : conversion.substr(0, end + 1);
  Edge e(J{{"node", body.at("node")}, {"conversion", conversion}});
  auto p = packed_edge(e);
  if (p.size() == 1 && p[0] == invalid) {
    // Rule (zero output byte): every rule above leaves a lane `invalid` only where it is known to
    // be zero bits (zero fillers, cleared mask lanes, shifted-in and zero-extended lanes). The
    // byte 0x00 is E4M3 +0.0, so the stored value is exactly 0 (e.g. padding rows of a
    // quantized output written as e4m3x2 of (0.0, 0.0)). O(1).
    ++arena.stats["output_packed_zero_bytes"];
    return arena.zero;
  }
  if (p.size() != 1)
    throw Unsupported("output byte does not identify a quantized scalar");
  ++arena.stats["output_packed_quantized_scalars"];
  // cvt.rn.satfinite.e4m3 of y is the round-to-nearest conversion of clamp(y, -448, 448) (always
  // that clamp). It is part of the imported value, so every comparison
  // route (whole families, output-point instances, partial functions) sees it; Arena::clamp leaves
  // y unchanged when its bounds lie inside the range. O(1).
  output_saturation = std::pair(Q(-448), Q(448));
  Id value = import(p[0], env);
  if (const auto &source = raw_nodes.at(p[0]).type; !floating(source))
    value = edge(value, J{{"node", p[0]}, {"conversion", "Bitcast(" + source + " -> f32)"}});
  ++arena.stats["saturated_output_clamps"];
  return arena.clamp(value, output_saturation->first, output_saturation->second);
}

inline auto Importer::family_environment(const J &f, const OutputPoint &point) -> Env {
  Env env;
  for (size_t i = 0; i < f["shape"].size(); ++i) {
    Q n = jq(f["shape"][i]);
    env[Id(i)] = point && point->first == i ? arena.constant(Q(point->second)) :
        n == 1 ? arena.zero : arena.var("output:" + std::to_string(i), 0, n - Q(1));
  }
  if(f.contains("coordinate_bindings")) {
    Env source;
    const auto& bindings=f.at("coordinate_bindings");
    if(!bindings.is_array())throw Unsupported("invalid output coordinate bindings");
    for(size_t i=0;i<bindings.size();++i) {
      const auto& binding=bindings[i];
      source[Id(i)]=edge(import(input_id(binding.at("node")),env),binding);
    }
    env=std::move(source);
  }
  return env;
}

inline auto Importer::family(const J &f, const std::string &expected_type, const OutputPoint &point) -> Id {
  output_saturation.reset();
  Env env=family_environment(f, point);
  if (auto result = packed_output(f["body"], env))
    return refuse_raw_byte_views(*result);
  Id n = edge(import(input_id(f["body"]["node"]), env), f["body"], true);
  if (mapping.value("output_value_semantics", "") == "ideal_real" &&
      arena.nodes[n].op == "floatbits")
    return refuse_raw_byte_views(arena.nodes[n].args[0]);
  if (mapping.value("output_value_semantics", "") == "ideal_real" &&
      floating(expected_type) && (arena.nodes[n].op=="readbits" || arena.nodes[n].op=="extractbits"))
    if (auto interpreted=initial_typed_bits(n,expected_type)) {
      ++arena.stats["typed_output_transport_reads"];
      return refuse_raw_byte_views(*interpreted);
    }
  if (mapping.value("output_value_semantics", "") == "ideal_real" &&
      floating(expected_type) && arena.nodes[n].op=="select")
    if (std::map<Id, std::optional<Id>> memo; auto interpreted=typed_selected_bits(n,expected_type,0,memo)) {
      ++arena.stats["typed_output_selected_transport_reads"];
      // A tournament of guarded choices becomes nested binary maxima; max is associative, so the
      // nested plain max shell is one max of its leaves (the reference's flat window max).
      if (arena.nodes[*interpreted].op == "max") {
        std::vector<Id> leaves, todo{*interpreted};
        while (!todo.empty()) {
          const Id y = todo.back(); todo.pop_back();
          const auto &node = arena.nodes[y];
          if (node.op == "max" && node.tag.empty() && node.data.empty()) todo.insert(todo.end(), node.args.begin(), node.args.end());
          else leaves.push_back(y);
        }
        interpreted = arena.maximum(std::move(leaves));
      }
      return refuse_raw_byte_views(*interpreted);
    }
  // Rule (integer word stored to a floating output): an output element of a floating
  // type T (f32, f16, bf16) whose stored value is an integer word of T's width with no conversion on the edge
  // (e.g. st.global.b32 of (e << 23)) holds those bits in memory, so its value is the word read as T: exactly
  // Bitcast(word -> T), the conversion the reference spells as .view(float32). The bitcast rules decide it
  // (Importer::cast: an integer-built exponent field with a zero fraction and a field proved in the normal
  // range is 2^(field - bias), exponent_field_power; selections of such words take each arm) or refuse it
  // precisely. Only after every typed-transport rule above (raw input bits keep their typed reads). Exact.
  // O(1) plus the bitcast rules.
  if (mapping.value("output_value_semantics", "") == "ideal_real" && f["body"].value("conversion", "").empty() &&
      (expected_type == "f32" || expected_type == "f16" || expected_type == "bf16")) {
    const std::string &stored = raw_nodes.at(input_id(f["body"]["node"])).type;
    if ((stored.starts_with("b") || stored.starts_with("u") || stored.starts_with("s")) && !stored.starts_with("bf") &&
        width(stored) == width(expected_type)) {
      ++arena.stats["integer_word_floating_outputs"];
      return refuse_raw_byte_views(cast(n, stored, expected_type, true));
    }
  }
  return byte_view_output(n);
}

// Rule (selected transport): a floating output that selects, through nested Selects, among raw
// bit views of input elements of the output's type (e.g. max_pool2d storing the bits of the chosen
// window element) is the same selection among the typed elements: a bitcast commutes with a
// selection. Each leaf must be an initial_typed_bits view; anything else declines. The selection is
// rebuilt by Arena::select, so a comparison-guarded choice may become a max. Memoized per node:
// O(distinct select nodes), depth 64.
inline auto Importer::typed_selected_bits(Id x, const std::string &type, unsigned depth,
                                          std::map<Id, std::optional<Id>> &memo) -> std::optional<Id> {
  if (auto it = memo.find(x); it != memo.end()) return it->second;
  const auto &n = arena.nodes[x];
  std::optional<Id> result;
  if (n.op == "readbits" || n.op == "extractbits") result = initial_typed_bits(x, type);
  // The stored bits of a floating value (floatbits of the output's type and width) read as that type are the
  // value, and the all-zero pattern is +0 (e.g. a selp.b32 of a quotient and 0). Exact. O(1).
  else if (n.op == "floatbits" && n.args.size() == 1 && n.tag == type && n.data.size() == 1 && n.data[0] == Q(width(type)))
    result = n.args[0];
  else if (x == arena.zero && floating(type)) result = arena.zero;
  else if (n.op == "select" && n.args.size() == 3 && depth < 64) {
    const Id p = n.args[0], t = n.args[1], f = n.args[2];
    if (const auto yes = typed_selected_bits(t, type, depth + 1, memo))
      if (const auto no = typed_selected_bits(f, type, depth + 1, memo)) result = arena.select(p, *yes, *no);
  }
  memo.emplace(x, result);
  return result;
}

inline auto Importer::family_type(const J &f) const -> std::string {
  const auto &body=f.at("body");
  if(body.contains("converted_type"))return body.at("converted_type");
  if(!body.value("conversion","").empty())return "";
  return raw_nodes.at(input_id(body.at("node"))).type;
}

} // namespace rg
