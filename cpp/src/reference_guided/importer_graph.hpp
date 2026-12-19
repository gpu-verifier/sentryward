#pragma once
#include "importer.hpp"

namespace rg {

inline auto Importer::import(Id root, const Env &env) -> Id {
  // The typed-word predicate rule applies to predicates built while this side imports.
  struct WordPredicateScope {
    Arena &arena;
    std::function<std::optional<Id>(const std::string &, Id, Id)> saved;
    ~WordPredicateScope() { arena.word_predicate = std::move(saved); }
  } word_scope{arena, arena.word_predicate};
  arena.word_predicate = [this](const std::string &op, Id x, Id y) { return typed_word_predicate(op, x, y); };
  struct Frame {
    Id i;
    Env env;
    bool ready;
  };
  std::vector<Frame> todo{{root, env, false}};
  // Reused key buffers: k holds this frame's key for the whole iteration,
  // probe the transient child keys. The cold log2, scale-guard and proved
  // Select paths below build their own keys.
  std::vector<Id> k, probe;
  while (!todo.empty()) {
    arena.check();
    Frame f = std::move(todo.back());
    todo.pop_back();
    if (cache.contains(key(k, f.i, f.env)))
      continue;
    const auto &n = raw_nodes[f.i];
    const auto &edges = n.operands;
    bool fold = n.kind == "Fold", empty = fold && Q(n.count) == 0;
    size_t len = empty ? 1 : edges.size();
    if (fold && !empty && unrolls_stacked_fold(f.i)) {
      std::vector<std::pair<Id, Env>> missing;
      if (auto result = unrolled_fold(f.i, f.env, missing, "stacked_folds_unrolled")) {
        cache.emplace(k, context ? context->apply(arena, *result) : *result);
        continue;
      }
      todo.push_back({f.i, f.env, false});
      for (auto &[raw, scope] : missing) todo.push_back({raw, std::move(scope), false});
      continue;
    }
    Env body = f.env;
    if (fold && !empty)
      body[n.level] = occurrence_binder(f.i, f.env);
    // Import the complete recognized numerical operation's input first.
    // Its bit decomposition is not a numeric cast; only a finite positive
    // input under ideal_real permits this complete compiler approximation.
    if(ideal)if(Id input=fp_idioms.log2_input(f.i);input!=invalid) {
      const auto input_key=key(input,f.env);
      if(!cache.contains(input_key)) {
        todo.push_back({f.i,f.env,false});todo.push_back({input,f.env,false});continue;
      }
      Id x=cache.at(input_key);
      if(arena.nodes[x].facts.finite && arena.nodes[x].facts.pos) {
        if(hardware_infinity(input,f.env))hardware_decline(f.i,{},f.env,"a floating-point idiom");
        auto result=arena.logarithm(x,true);
        cache.emplace(k,context?context->apply(arena,result):result);
        ++arena.stats["ideal_compiler_log2_polynomials"];continue;
      }
    }
    // The same contract for the complete log1pf expansion: ideal log(1 + u) on a finite u >= 0.
    // There log1p is finite and the expansion returns its main path (-0 for u = -0).
    if(ideal)if(Id input=fp_idioms.log1p_input(f.i);input!=invalid) {
      const auto input_key=key(input,f.env);
      if(!cache.contains(input_key)) {
        todo.push_back({f.i,f.env,false});todo.push_back({input,f.env,false});continue;
      }
      Id x=cache.at(input_key);
      if(arena.nodes[x].facts.finite && arena.nodes[x].facts.nn) {
        if(hardware_infinity(input,f.env))hardware_decline(f.i,{},f.env,"a floating-point idiom");
        auto result=arena.logarithm(arena.add({arena.one,x}));
        cache.emplace(k,context?context->apply(arena,result):result);
        ++arena.stats["ideal_compiler_log1p_polynomials"];continue;
      }
    }
    // A complete CUDA math library expansion (FloatingIdiomPlan::match_libm) is the ideal function of its argument(s)
    // under ideal_real, for finite arguments; the expansion's guard paths for NaN, infinities and out-of-range
    // arguments are outside the model. A hardware infinity on an argument declines as for the log2 idiom. O(1) after
    // the arguments.
    if(ideal)if(const auto *libm=fp_idioms.libm(f.i)) {
      bool pending=false;
      for(Id input:libm->inputs)if(input!=invalid && !cache.contains(key(input,f.env))) {
        if(!pending)todo.push_back({f.i,f.env,false});
        todo.push_back({input,f.env,false});pending=true;
      }
      if(pending)continue;
      std::vector<Id> xs;
      for(Id input:libm->inputs)if(input!=invalid)xs.push_back(cache.at(key(input,f.env)));
      // Rule (partial logarithm): a logf / log2f expansion of an argument not proved finite
      // is still the partial real logarithm (ideal_libm_function; undefined unless the argument is proved finite
      // and positive), so no value is claimed where the argument may be infinite, zero, negative or undefined.
      const bool partial_logarithm=xs.size()==1 &&
          (std::string(libm->function)=="log" || std::string(libm->function)=="log2");
      if(partial_logarithm || std::all_of(xs.begin(),xs.end(),[&](Id x){return arena.nodes[x].facts.finite;})) {
        for(Id input:libm->inputs)if(input!=invalid && hardware_infinity(input,f.env))
          hardware_decline(f.i,{},f.env,"a math library expansion");
        if(auto result=ideal_libm_function(arena,libm->function,xs)) {
          // A rounding sunk below the expansion's zero guard (match_libm, rule rounded root) applies to the
          // function's value, as the reference's own Ceil / Floor / Round / Trunc (round_integral).
          if(libm->rounding){*result=round_integral(*result,libm->rounding);++arena.stats["ideal_libm_rounded_roots"];}
          cache.emplace(k,context?context->apply(arena,*result):*result);
          ++arena.stats[std::string("ideal_libm_")+libm->function];continue;
        }
      }
    }
    // Rule (signed floor division idiom, integer_idiom_pass.hpp): the node is floor(x / 2^k) of its s32
    // input x for every x, so it is idiv(x, 2^k) of x's value. Exact. O(1) after x.
    if(Id input=int_idioms.floor_input(f.i);input!=invalid) {
      const auto input_key=key(input,f.env);
      if(!cache.contains(input_key)) {
        todo.push_back({f.i,f.env,false});todo.push_back({input,f.env,false});continue;
      }
      auto result=arena.idiv(cache.at(input_key),pow2(int_idioms.floor_bits(f.i)));
      cache.emplace(k,context?context->apply(arena,result):result);
      ++arena.stats["signed_floor_division_idioms"];continue;
    }
    // Rule (exclusive OR as a difference, integer_idiom_pass.hpp): the Subtract
    // (a | b) - (a & b) is a ^ b of the same two operand edges for every a and b, so it is imported as that
    // BitXor (Importer::make); the bit-by-bit AND and the OR are not imported for it. O(1) after a and b.
    if(Id source=int_idioms.xor_input(f.i);source!=invalid) {
      const auto &operands=raw_nodes[source].operands;
      bool pending=false;
      for(const auto &e:operands)if(!cache.contains(key(e.node,f.env))) {
        if(!pending)todo.push_back({f.i,f.env,false});
        todo.push_back({e.node,f.env,false});pending=true;
      }
      if(pending)continue;
      std::vector<Id> xs;
      for(const auto &e:operands)xs.push_back(edge(cache.at(key(e.node,f.env)),e));
      RawNode exclusive=raw_nodes[source];
      exclusive.name="BitXor";
      Id result=make(exclusive,xs,f.env,f.env);
      cache.emplace(k,context?context->apply(arena,result):result);
      ++arena.stats["xor_difference_idioms"];continue;
    }
    if (auto read = finite_scale_guard(n)) {
      const auto &input=raw_nodes.at(read->first);
      const auto &address=input.operands[0];
      const auto &chosen=edges[2]; // finite format excludes its exact NaN encoding
      auto address_key=key(address.node,f.env), chosen_key=key(chosen.node,f.env);
      if (!cache.contains(address_key)) {
        todo.push_back({f.i,f.env,false});
        todo.push_back({address.node,f.env,false});
        continue;
      }
      Id offset=edge(cache.at(address_key),address);
      // Reuse checked layout, alignment and range validation for this byte.
      typed_read(input.name,offset,"u8",true);
      require_contract_coverage(*contract->find(mapped_name(side_inputs,"allocations",input.name),read->second),input.name,offset,1);
      contract->applied.emplace(side,mapped_name(side_inputs,"allocations",input.name),read->second);
      if (!cache.contains(chosen_key)) {
        todo.push_back({f.i,f.env,false});
        todo.push_back({chosen.node,f.env,false});
        continue;
      }
      cache.emplace(k,edge(cache.at(chosen_key),chosen));
      if(hardware_infinity(chosen,f.env))hardware_infinity_keys.insert(k);
      ++arena.stats["finite_"+read->second+"_nan_branches_eliminated"];
      continue;
    }
    // A proved condition must be evaluated before importing either arm.
    // In particular an unreachable NaN/unsupported arm is not a blocker.
    // Unknown conditions still require both arms; no speculative assumption.
    if(n.kind=="Operation" && n.name=="Select" && n.attributes.empty() && edges.size()==3) {
      const auto condition_key=key(edges[0].node,f.env);
      if(!cache.contains(condition_key)) {
        todo.push_back({f.i,f.env,false});todo.push_back({edges[0].node,f.env,false});continue;
      }
      Id condition=edge(cache.at(condition_key),edges[0]);
      if(context)condition=context->apply(arena,condition);
      if(condition==arena.zero || condition==arena.one) {
        const auto& chosen=edges[condition==arena.one?1:2];const auto selected_key=key(chosen.node,f.env);
        if(!cache.contains(selected_key)) {
          todo.push_back({f.i,f.env,false});todo.push_back({chosen.node,f.env,false});continue;
        }
        Id selected=edge(cache.at(selected_key),chosen);
        if(hardware_infinity(chosen,f.env))hardware_infinity_keys.insert(k);
        cache.emplace(k,context?context->apply(arena,selected):selected);
        ++arena.stats["proved_select_arms_imported"];continue;
      }
    }
    if (!f.ready) {
      todo.push_back({f.i, f.env, true});
      for (size_t j = len; j-- > 0;) {
        const Env &ctx = fold && j == 1 ? body : f.env;
        Id r = edges[j].node;
        if (!cache.contains(key(probe, r, ctx)))
          todo.push_back({r, ctx, false});
      }
      continue;
    }
    // The ready frame chooses the Fold's binder again. A leaf Fold of the same level and count
    // imported in between may have recorded a shared binder (occurrence_binder), so the choice
    // can differ from the initial frame's; the body is then imported under this one. Every
    // admitted binder is exact (alpha-equivalence), and the next choice is the same.
    if (fold && !empty && !cache.contains(key(probe, edges[1].node, body))) {
      todo.push_back({f.i, f.env, true});
      todo.push_back({edges[1].node, body, false});
      continue;
    }
    if (fold && !empty && n.reducer == "Min" && first_argmax_fold_pattern(f.i)) {
      std::vector<std::pair<Id, Env>> missing;
      if (auto result = first_argmax_fold(f.i, f.env, missing)) {
        if (const auto tainted = tainted_operands(f.i, f.env, body); !tainted.empty())
          carry_hardware_infinity(f.i, k, {cache.at(key(probe, edges[0].node, f.env)),
                                           cache.at(key(probe, edges[1].node, body))}, tainted, *result);
        cache.emplace(k, context ? context->apply(arena, *result) : *result);
        continue;
      }
      if (!missing.empty()) {
        todo.push_back({f.i, f.env, true});
        for (auto &[raw, scope] : missing) todo.push_back({raw, std::move(scope), false});
        continue;
      }
    }
    if (fold && !empty && unrolls_fixed_table_fold(f.i) &&
        reads_fixed_table_at(cache.at(key(probe, edges[1].node, body)), body.at(n.level))) {
      std::vector<std::pair<Id, Env>> missing;
      if (auto result = unrolled_fold(f.i, f.env, missing)) {
        cache.emplace(k, context->apply(arena, *result));
        continue;
      }
      todo.push_back({f.i, f.env, true});
      for (auto &[raw, scope] : missing) todo.push_back({raw, std::move(scope), false});
      continue;
    }
    std::vector<Id> xs;
    for (size_t j = 0; j < len; ++j) {
      const Env &ctx = fold && j == 1 ? body : f.env;
      Id operand=cache.at(key(probe,edges[j].node,ctx));
      xs.push_back(fp_idioms.is_power(f.i) && j==0 ? operand : edge(operand,edges[j]));
    }
    const auto tainted = tainted_operands(f.i, f.env, body);
    Id result;
    if((fp_idioms.is_rounding(f.i) || fp_idioms.is_power(f.i)) && !tainted.empty())
      hardware_decline(f.i, xs, f.env, "a floating-point idiom");
    if(fp_idioms.is_rounding(f.i)) {
      result=fp_idioms.lower_rounding(arena,xs);
      ++arena.stats["fp_idiom_rounding_instances"];
    } else if(fp_idioms.is_power(f.i)) {
      Id exponent=arena.sub(xs[0],arena.constant(12583039));
      Id biased=arena.add({exponent,arena.constant(127)});
      // The proved biased exponent is an integer in [1,253]; mantissa/sign
      // are zero after the 32-bit shift. Other integer consumers keep exact bits.
      result=arena.mul({arena.constant(Q(pow2(23))),biased});
      Id power = arena.exp2(exponent);
      power_bit_values.emplace(result,power);
      ++arena.stats["fp_idiom_power_instances"];
    } else if (auto exact = hardware_value(f.i, xs, tainted, f.env)) {
      result = *exact;
    } else {
      const auto ideal_xs = empty ? std::nullopt : ideal_rounded_operands(n, xs);
      result = empty ? xs[0] : make(n, ideal_xs ? *ideal_xs : xs, f.env, body);
      if (!tainted.empty()) carry_hardware_infinity(f.i, k, xs, tainted, result);
    }
    // Restrict local decoder proofs to arithmetic/selection boundaries. Raw
    // transports keep their original provenance for subsequent typed casts.
    if(n.kind=="Operation" && (n.name=="Add" || n.name=="Subtract" || n.name=="Multiply" ||
        n.name=="PtxMultiplyAdd" || n.name=="Fma" || n.name=="Select")) {
      if(n.name=="Select" && fp4_reference_boundaries.contains(f.i))
        result=fp4_boundaries.normalize_fp4_boundary(result,
            [&](Id source,unsigned lo,unsigned count) {
              return canonical_packed_slice(source,lo,count);
            });
      result=normalize_packed_decoder(result);
    }
    result=gathered_at_argmax(n,xs,result);
    cache.emplace(k, context ? context->apply(arena,result) : result);
    ++arena.counter(Arena::Hot::imported_context_nodes);
  }
  return cache.at(key(probe, root, env));
}

// Recognize one complete binary32 compiler LSE tail under ideal_real.
// This node means ln(mass) + ln(2)*pivot_in_log2_units. Only the
// witnessed tail's rounded ln(2) is idealized; neither the mass's exp2
// coefficients nor unrelated ln(2)/log2(e) literals are changed.
// The raw scan has fixed depth and arity (at most four orientations).
inline auto Importer::compiler_lse(const RawNode &root, const Env &env) -> std::optional<Id> {
  if (!ideal) return {};
  auto operation = [](const RawNode &node, const char *name, size_t arity) {
    return node.kind == "Operation" && node.name == name && node.type == "f32" &&
           (node.attributes.empty() || node.attributes == "ideal_arithmetic") &&
           node.operands.size() == arity &&
           std::all_of(node.operands.begin(), node.operands.end(),
                       [](const Edge &edge) { return edge.conversion.empty(); });
  };
  auto literal = [&](Id raw, const Q &value) {
    const auto &node = raw_nodes.at(raw);
    if (node.kind != "Constant" || node.type != "f32" || !node.operands.empty()) return false;
    // Constants have no free indices. Reuse their checked binary32 value;
    // probing this optional idiom must not reparse infinity/hex spellings.
    const Id *found = cache.find(std::span<const Id>(&raw, 1));
    if (!found) return false;
    auto decoded = arena.value(*found);
    return decoded && *decoded == value;
  };
  auto imported = [&](Id raw) -> std::optional<Id> {
    if (const Id *found = cache.find(key(raw, env))) return *found;
    return {};
  };
  if (!operation(root, "Multiply", 2)) return {};
  static const Q compiler_ln2(1453635, 2097152);
  static const Q compiler_score_scale(12102203, 67108864);
  for (unsigned side = 0; side != 2; ++side) {
    const auto &sum = raw_nodes.at(root.operands[1-side].node);
    // The exporter retains fused arithmetic and its operand-edge types.
    // Recognize the same complete compiler tail without rewriting that
    // provenance into a guessed Multiply/Add sequence.
    if (literal(root.operands[side].node, compiler_ln2) &&
        sum.kind == "Operation" && sum.name == "Fma" && sum.type == "f32" &&
        sum.attributes == "rounding=nearest-even " && sum.operands.size() == 3 &&
        sum.operands[2].conversion.empty()) {
      const auto &log = raw_nodes.at(sum.operands[2].node);
      if (log.kind == "Operation" && log.name == "PtxLog2" && log.type == "f32" &&
          log.attributes == "source=f32.approx.ftz.f32 source_type=f32" &&
          log.operands.size() == 1 && log.operands[0].conversion.empty() &&
          raw_nodes.at(log.operands[0].node).type == "f32") {
        for (unsigned j = 0; j < 2; ++j) {
          const Edge &coefficient = sum.operands[j], &value = sum.operands[1-j];
          const auto &raw = raw_nodes.at(coefficient.node);
          bool typed_constant = raw.kind == "Constant" &&
              ((raw.type == "f32" && coefficient.conversion.empty()) ||
               (raw.type == "b32" && coefficient.conversion == "Bitcast(b32 -> f32)"));
          if (!typed_constant || !value.conversion.empty() || raw_nodes.at(value.node).type != "f32") continue;
          auto c = imported(coefficient.node), v = imported(value.node), mass = imported(log.operands[0].node);
          if (!c || !v || !mass || arena.value(edge(*c, coefficient)) != compiler_score_scale ||
              !arena.nodes[*v].facts.finite || !arena.nodes[*mass].facts.finite || !arena.nodes[*mass].facts.pos) continue;
          Id pivot = arena.mul({arena.constant(compiler_score_scale), *v});
          ++arena.stats["ideal_compiler_lse_sequences"];
          ++arena.stats["ideal_compiler_fma_lse_sequences"];
          return arena.intern("ideal_lse", {*mass, pivot}, {}, "ptx_lg2_f32", {true, false, false});
        }
      }
    }
    if (!operation(sum, "Add", 2) ||
        !literal(root.operands[side].node, compiler_ln2)) continue;
    for (unsigned log_side = 0; log_side != 2; ++log_side) {
      const auto &log = raw_nodes.at(sum.operands[log_side].node);
      Id scaled_raw = sum.operands[1-log_side].node;
      const auto &scaled = raw_nodes.at(scaled_raw);
      if (log.kind != "Operation" || log.name != "PtxLog2" || log.type != "f32" ||
          log.attributes != "source=f32.approx.ftz.f32 source_type=f32" ||
          log.operands.size() != 1 || !log.operands[0].conversion.empty() ||
          raw_nodes.at(log.operands[0].node).type != "f32" ||
          !operation(scaled, "Multiply", 2)) continue;
      bool scale_witness = false;
      for (unsigned scalar_side = 0; scalar_side != 2; ++scalar_side)
        scale_witness |= literal(scaled.operands[scalar_side].node, compiler_score_scale) &&
                         raw_nodes.at(scaled.operands[1-scalar_side].node).type == "f32";
      if (!scale_witness) continue;
      auto mass = imported(log.operands[0].node), pivot = imported(scaled_raw);
      if (!mass || !pivot || !arena.nodes[*mass].facts.finite || !arena.nodes[*mass].facts.pos ||
          !arena.nodes[*pivot].facts.finite) continue;
      ++arena.stats["ideal_compiler_lse_sequences"];
      return arena.intern("ideal_lse", {*mass, *pivot}, {}, "ptx_lg2_f32", {true, false, false});
    }
  }
  return {};
}

// The value of a literal operand after its edge conversion, or nullopt.
inline auto Importer::literal_operand(const Edge &e) -> std::optional<Q> {
  const auto &raw = raw_nodes.at(e.node);
  if (raw.kind != "Constant") return {};
  try { return arena.value(edge(literal(raw.name, raw.type), e)); }
  catch (const Unsupported &) { return {}; }
}

// Rule (ideal_real): a literal whose value is the round-to-nearest value of ln 2 or log2(e) in the
// format of the floating Add, Subtract, Multiply, Fma, Divide or Reciprocal it is an operand of denotes that exact
// constant: ln 2 (Arena::natural_log2) or 1/ln 2; a negated literal denotes the negated constant. This
// idealizes the constant's own rounding error (about 3e-9 relative in binary32), as lg2.approx and
// ex2.approx are ideal. Any other use (comparison, selection, bit operation, hardware-exact value) keeps
// the literal's binary value. Returns the operands with the replacements, or nullopt if none. O(operands).
inline auto Importer::ideal_rounded_operands(const RawNode &n, const std::vector<Id> &xs) -> std::optional<std::vector<Id>> {
  if (!ideal || !ideal_arithmetic_operation(n) || xs.size() != n.operands.size()) return {};
  std::optional<std::vector<Id>> result;
  for (size_t j = 0; j < xs.size(); ++j) {
    if (raw_nodes.at(n.operands[j].node).kind != "Constant") continue;
    const auto value = arena.value(xs[j]);
    if (!value) continue;
    bool replaced = false;
    for (const auto &c : rounded_constants(n.type)) {
      if (*value != c.high && *value != -c.high) continue;
      const Id exact = c.ln2 ? arena.natural_log2() : arena.inverse_natural_log2();
      if (!result) result = xs;
      (*result)[j] = *value == c.high ? exact : arena.neg(exact);
      ++arena.stats["ideal_rounded_constants"];
      replaced = true;
      break;
    }
    // Rule (folded constant, folded_constant.hpp): a literal that is the correctly rounded value of an exact
    // constant of the other side reads as that constant.
    if (replaced) continue;
    if (const auto folded = folded_constant_operand(n, j, xs[j])) {
      if (!result) result = xs;
      (*result)[j] = *folded;
    }
  }
  return result;
}

// The folded-constant reading of operand j (a literal of value x) of the floating arithmetic operation n: the
// other side's unique exact constant r with RN(r) = x in the operation's format or the literal's own (a
// reciprocal constant only for a Multiply or Fma multiplicand, an exponent coefficient only for a Multiply of this
// side's exponent argument in the other base); r is built in the Arena
// once and its rounding is checked again on the built node. nullopt: the literal keeps its value. O(log
// candidates) per literal operand, plus one build per constant read.
inline auto Importer::folded_constant_operand(const RawNode &n, size_t j, Id x) -> std::optional<Id> {
  if (!folded_constants || !folded_source || folded_constants->by_rounding.empty()) return {};
  const auto value = arena.value(x);
  if (!value || *value == 0) return {};
  const std::string *formats[2] = {&n.type, &raw_nodes.at(n.operands[j].node).type};
  for (unsigned which = 0; which != 2; ++which) {
    if (which == 1 && *formats[1] == n.type) break;
    const std::string &format = *formats[which];
    const auto f = constant_conversion_format(format);
    if (!f) continue;
    const auto found = folded_constants->by_rounding.find({format, *value});
    if (found == folded_constants->by_rounding.end()) continue;
    if (found->second.size() != 1) { ++arena.stats["folded_constant_ambiguous"]; return {}; }
    auto &c = folded_constants->candidates[found->second.front()];
    const bool multiplicand = n.name == "Multiply" || (n.name == "Fma" && j < 2);
    if (c.role == FoldedConstantTable::Candidate::reciprocal && !multiplicand) continue;
    if (c.role == FoldedConstantTable::Candidate::natural_exponent || c.role == FoldedConstantTable::Candidate::binary_exponent) {
      // Only a Multiply in this side's exponent argument of the other base (exponent_operations).
      const auto id = static_cast<size_t>(&n - raw_nodes.data());
      const auto mark = id < raw_nodes.size() ? folded_exponent_ops.find(Id(id)) : folded_exponent_ops.end();
      const char wanted = c.role == FoldedConstantTable::Candidate::natural_exponent ? '2' : 'e';
      if (mark == folded_exponent_ops.end() || mark->second != wanted) continue;
    }
    if (!c.built) {
      Id r = invalid;
      switch (c.role) {
        case FoldedConstantTable::Candidate::value:
          r = folded_source->import(c.raw, Env{});
          break;
        case FoldedConstantTable::Candidate::reciprocal:
          r = arena.recip(folded_source->edge_conversion(folded_source->import(c.raw, Env{}), c.edge));
          break;
        case FoldedConstantTable::Candidate::natural_exponent:
          r = arena.mul({arena.constant(c.coefficient), arena.inverse_natural_log2()});
          break;
        case FoldedConstantTable::Candidate::binary_exponent:
          r = arena.mul({arena.constant(c.coefficient), arena.natural_log2()});
          break;
      }
      c.built = r;
    }
    // The built node is checked again (once per format): its own enclosure must round to x, the key it was
    // found under (else the literal keeps its value).
    auto check = c.checked.find(format);
    if (check == c.checked.end()) {
      ConstantEnclosure enclosure(arena);
      const auto exact = enclosure.of(*c.built);
      const auto rounded = exact ? rounded_constant(*exact, *f) : std::nullopt;
      check = c.checked.emplace(format, rounded && *rounded == *value && !dyadic_point(*exact)).first;
    }
    if (!check->second) {
      ++arena.stats["folded_constant_undecided"];
      continue;
    }
    ++arena.stats["folded_constant_readings"];
    return *c.built;
  }
  return {};
}

// A high/low split constant: Fma(x, RN(c - RN(c)), Fma(x, RN(c), z)) is x*c + z, as nvcc's expf
// computes x*log2(e). With the high part read as c (ideal_rounded_operands), the low part adds no
// further term, so the outer Fma is the inner one's value. The multiplicand x must be the same edge
// in both, and the low part must carry the high part's sign. O(1).
inline auto Importer::split_constant_low_part(const RawNode &n) -> bool {
  if (!ideal || !ideal_arithmetic_operation(n) || n.name != "Fma" || n.operands.size() != 3 ||
      !n.operands[2].conversion.empty()) return false;
  const auto &inner = raw_nodes.at(n.operands[2].node);
  if (!ideal_arithmetic_operation(inner) || inner.name != "Fma" || inner.type != n.type ||
      inner.operands.size() != 3) return false;
  const auto same = [](const Edge &x, const Edge &y) { return x.node == y.node && x.conversion == y.conversion; };
  for (unsigned i = 0; i != 2; ++i) for (unsigned j = 0; j != 2; ++j) {
    if (!same(n.operands[1 - i], inner.operands[1 - j])) continue;
    const auto low = literal_operand(n.operands[i]), high = literal_operand(inner.operands[j]);
    if (!low || !high) continue;
    for (const auto &c : rounded_constants(n.type))
      if ((*high == c.high && *low == c.low) || (*high == -c.high && *low == -c.low)) {
        ++arena.stats["ideal_split_constant_pairs"];
        return true;
      }
  }
  return false;
}

} // namespace rg
