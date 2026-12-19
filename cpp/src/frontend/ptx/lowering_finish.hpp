#pragma once
#include "lowering_impl.hpp"

namespace sentryward::frontend::ptx {
// PTX ISA mbarrier.inval: after invalidation the 8 bytes may be reused, also as a new mbarrier
// (mbarrier.init). Triton persistent kernels re-initialize one barrier object per tile between
// CTA-wide bar.sync's (`init; bar.sync; ...; bar.sync; inval` in the loop). Each init..inval is a
// separate lifetime. An operation's lifetime (epoch) on such an object is decided by the CTA-wide
// rendezvous it follows: a full-CTA bar.sync/barrier.sync (no thread count) is passed by every
// thread of the CTA in the same order (checked: the same sequence of such barriers in every
// thread), so with g(x) the number of them before x in its thread, an invalidation v by thread a
// happens before an operation x of another thread when g(v) < g(x) and after it when g(v) > g(x).
// The epoch of x is the number of invalidations of the object that happen before it: those of
// other threads with g(v) < g(x) plus its own thread's earlier ones. An invalidation by another
// thread with g(v) = g(x) leaves x unordered with it, and an operation of another CTA (a remote
// arrive) is not covered: either keeps the object one lifetime (mbarrier_inval_lifetime). The
// epoch-k operations then form lifetime k (BarrierTable::Epoch), which the check below requires to
// have one initialization and to finish before its invalidation, so the assignment holds in
// every execution. Only objects with more than one invalidation or initialization are touched.
// O(instructions) for one pass, plus O(references x invalidations) per touched object.
void ModelLowerer::Impl::BarrierEpochs() {
  if (barrier_invalidations.empty()) return;
  std::map<BarrierLifetimeId, unsigned> initializers;
  std::map<std::uint64_t, BarrierLifetimeId> inval_of;
  for (const auto &[barrier, invalidations] : barrier_invalidations)
    for (const auto id : invalidations) inval_of.emplace(id.value(), barrier);
  for (const auto &inst : source.program.instructions)
    if (const auto *init = std::get_if<MBarrierInit>(&inst.op); init && barrier_invalidations.contains(init->barrier))
      ++initializers[init->barrier];
  std::set<BarrierLifetimeId> multi;
  for (const auto &[barrier, invalidations] : barrier_invalidations)
    if (invalidations.size() > 1 || initializers[barrier] > 1) multi.insert(barrier);
  if (multi.empty()) return;
  ProfileScope profile("frontend.model.barrier_epochs");
  // A CTA's threads: its actors (a full-CTA barrier counts every one of them).
  std::unordered_map<std::uint32_t, std::uint32_t> cta_threads;
  for (const auto &actor : source.program.actors) ++cta_threads[actor.cta.value()];
  struct Reference { InstId id; int effect; std::uint32_t actor, generation, own; };
  struct Invalidation { InstId id; std::uint32_t actor, generation, own; };
  std::map<BarrierLifetimeId, std::vector<Reference>> references;
  std::map<BarrierLifetimeId, std::vector<Invalidation>> invalidations;
  std::unordered_map<std::uint32_t, std::uint32_t> generation;
  std::unordered_map<std::uint32_t, std::uint64_t> sequence;  // hash of the full barriers passed
  std::map<std::pair<std::uint32_t, BarrierLifetimeId>, std::uint32_t> own;
  for (const auto &inst : source.program.instructions) {
    const auto actor = source.program.instructions.actor(inst.id.value()).value();
    if (const auto *sync = std::get_if<NamedBarrierSync>(&inst.op);
        sync && sync->expected_arrivals == cta_threads[source.program.actors.at(actor).cta.value()]) {
      ++generation[actor];
      auto &h = sequence[actor];
      h = h * 1000003u + sync->barrier.value() + 1;
      continue;
    }
    if (const auto found = inval_of.find(inst.id.value()); found != inval_of.end() && multi.contains(found->second)) {
      auto &count = own[{actor, found->second}];
      invalidations[found->second].push_back({inst.id, actor, generation[actor], count});
      ++count;
      continue;
    }
    const auto note = [&](BarrierLifetimeId barrier, int effect) {
      if (multi.contains(barrier))
        references[barrier].push_back({inst.id, effect, actor, generation[actor], own[{actor, barrier}]});
    };
    std::visit([&](const auto &op) {
      using Op = std::decay_t<decltype(op)>;
      if constexpr (requires { op.barrier; }) note(op.barrier, -1);
      if constexpr (std::is_same_v<Op, AsyncOp>)
        for (std::uint32_t index = 0; index < op.effects.size(); ++index)
          if (op.effects[index].completion)
            std::visit([&](const auto &action) { note(action.barrier, int(index)); }, *op.effects[index].completion);
    }, inst.op);
  }
  // Every thread of a CTA passes the same full-CTA barriers in the same order.
  std::map<std::uint32_t, std::pair<std::uint32_t, std::uint64_t>> cta_sequence;
  std::set<std::uint32_t> inconsistent;
  for (const auto &actor : source.program.actors) {
    const auto a = actor.id.value(), cta = actor.cta.value();
    const auto key = std::pair{generation[a], sequence[a]};
    const auto [it, fresh] = cta_sequence.try_emplace(cta, key);
    if (!fresh && it->second != key) inconsistent.insert(cta);
  }
  const auto cta_of = [&](std::uint32_t actor) { return source.program.actors.at(actor).cta.value(); };
  for (const auto barrier : multi) {
    const auto &invals = invalidations[barrier];
    auto &refs = references[barrier];
    if (invals.empty() || refs.empty()) continue;
    const auto owner = cta_of(invals.front().actor);
    bool ambiguous = inconsistent.contains(owner);
    const auto epoch = [&](std::uint32_t actor, std::uint32_t g, std::uint32_t mine) -> std::optional<std::uint32_t> {
      std::uint32_t k = mine;
      for (const auto &v : invals) {
        if (v.actor == actor) continue;
        if (v.generation == g) return std::nullopt;
        if (v.generation < g) ++k;
      }
      return k;
    };
    for (const auto &v : invals) ambiguous = ambiguous || cta_of(v.actor) != owner;
    std::vector<std::uint32_t> epochs;
    for (const auto &r : refs) {
      const auto k = cta_of(r.actor) == owner ? epoch(r.actor, r.generation, r.own) : std::nullopt;
      if (!k) { ambiguous = true; break; }
      epochs.push_back(*k);
    }
    // Invalidation j ends lifetime j: the epochs of the invalidations are 0, 1, ... in order.
    std::vector<std::optional<std::uint32_t>> ends(invals.size());
    for (std::size_t j = 0; j < invals.size() && !ambiguous; ++j) {
      ends[j] = epoch(invals[j].actor, invals[j].generation, invals[j].own);
      ambiguous = !ends[j] || *ends[j] >= invals.size();
    }
    if (!ambiguous) {
      std::set<std::uint32_t> distinct;
      for (const auto &e : ends) distinct.insert(*e);
      ambiguous = distinct.size() != invals.size();
    }
    if (ambiguous) continue;  // one lifetime: the check below reports mbarrier_inval_lifetime
    std::vector<BarrierLifetimeId> ids(invals.size() + 1, barrier);
    for (std::uint32_t k = 1; k <= invals.size(); ++k) ids[k] = barriers.Epoch(barrier, k);
    for (std::size_t n = 0; n < refs.size(); ++n) {
      const auto id = ids.at(epochs[n]);
      if (id == barrier) continue;
      auto &op = source.editInstruction(refs[n].id).op;
      std::visit([&](auto &edited) {
        using Op = std::decay_t<decltype(edited)>;
        if (refs[n].effect == -1) {
          if constexpr (requires { edited.barrier; }) edited.barrier = id;
        } else if constexpr (std::is_same_v<Op, AsyncOp>) {
          std::visit([&](auto &action) { action.barrier = id; }, *edited.effects.at(refs[n].effect).completion);
        }
      }, op);
    }
    if (barrier_invalidations.at(barrier).size() != invals.size())
      throw std::logic_error("internal error: mbarrier invalidation bookkeeping (epochs)");
    barrier_invalidations.erase(barrier);
    for (std::size_t j = 0; j < invals.size(); ++j) barrier_invalidations[ids.at(*ends[j])].push_back(invals[j].id);
  }
}
LoweringResult ModelLowerer::Impl::Finish() {
  ProfileScope profile("frontend.model.finalize");
  // Class mode: the class size of an occurrence's unit (by its actor's CTA, or by a CTA's coordinates).
  const auto actor_weight = [&](ActorId actor) -> std::uint64_t {
    if (!units) return 1;
    return units->Weight(source.program.actors.at(actor.value()).cta.value());
  };
  const auto instruction_weight = [&](InstId id) -> std::uint64_t {
    return actor_weight(source.program.instructions.actor(id.value()));
  };
  if (units) {
    // A CTA whose lowering emitted a diagnostic closed its class (a ReportBearing event), so it
    // stands for itself.
    for (const auto cta : diagnostic_ctas)
      if (units->Weight(cta) != 1)
        throw std::logic_error(
            "internal error: CTA class bookkeeping (a CTA with a lowering diagnostic stands for other CTAs)");
    // Unit closure: every barrier owner and every cluster collective (keyed by its cluster
    // origin) belongs to a consumed unit. (Group2 lifetimes pair inside a cluster by construction:
    // PairGroup2Lifetimes buckets them by cluster origin.)
    const auto representative = [&](Coordinates cta) {
      for (int axis = 0; axis < 3; ++axis)
        if (cta[axis] >= units->grid[axis]) return false;
      const auto unit = units->UnitOf(units->Linear(cta));
      return units->classes.at(units->units.at(unit).klass).units.front() == unit;
    };
    for (const auto &owner : barriers.Owners())
      if (!representative(owner)) throw algorithm::UnitClassRestart{"unit_closure"};
    for (const auto &[key, arrivals] : cluster_arrivals)
      if (!representative(std::get<0>(key))) throw algorithm::UnitClassRestart{"unit_closure"};
    units->add_time_orders = orders.size();
  }
  std::vector<Group2LifetimeResult> group2_results;
  if (!group2_sites.empty()) {
    ProfileScope group2("frontend.model.group2_pairing");
    bool all = true;
    for (const auto &[dimensions, sites] : group2_sites) {
      auto result = PairGroup2Lifetimes(sites, dimensions);
      orders.insert(orders.end(), result.required_orders.begin(),
                    result.required_orders.end());
      for (const auto &limitation : result.verification_limitations)
        limitations[limitation.code] = limitation.message;
      all &= result.ParticipationProven();
      group2_results.push_back(std::move(result));
    }
    if (all)
      limitations.erase("tmem_group2_pairing");
    limitations["tmem_group2_optional_blocking"] =
        "Paired allocation management may block on peer participation; "
        "preserving termination needs an additional progress check.";
  }
  DistributedSharedLifetimes();
  source.finishEdges();
  BarrierEpochs();
  if (!barrier_invalidations.empty()) {
    std::map<BarrierLifetimeId,std::vector<MilestoneRef>> uses;
    std::map<BarrierLifetimeId,unsigned> initializers;
    for (const auto &inst : source.program.instructions) {
      std::visit([&](const auto &op) {
        if constexpr (requires {op.barrier;}) {
          if (barrier_invalidations.contains(op.barrier)) uses[op.barrier].push_back(Ref(inst.id));
          if constexpr (std::is_same_v<std::decay_t<decltype(op)>,MBarrierInit>) ++initializers[op.barrier];
        }
      },inst.op);
      if (const auto *op=std::get_if<AsyncOp>(&inst.op))
        for (std::uint32_t index=0;index<op->effects.size();++index)
          if (op->effects[index].completion) std::visit([&](const auto &action) {
            if (barrier_invalidations.contains(action.barrier)) uses[action.barrier].push_back(Ref(inst.id,Milestone::kEffect,index));
          },*op->effects[index].completion);
    }
    for (const auto &[barrier,invalidations] : barrier_invalidations) {
      if (invalidations.size()!=1 || initializers[barrier]!=1) {
        Diagnostic("mbarrier_inval_lifetime","invalidation requires a single initialization and final invalidation",
                   nullptr, nullptr, Json::object(), instruction_weight(invalidations.front()));
        continue;
      }
      for (auto use : uses[barrier]) orders.push_back({"mbarrier_final_invalidation",use,Ref(invalidations.front(),Milestone::kIssue),
          "Every operation on the mbarrier must finish before its final invalidation."});
    }
  }
  std::map<ClusterKey, InstId> gates;
  std::map<InstId, InstId> replacements;
  // PTX ISA barrier.cluster.wait: "wait for all non-exited threads of the cluster to perform
  // barrier.cluster.arrive". A phase with fewer arrivals than the cluster's threads completes
  // when every missing thread exits: each missing thread must end at ret/exit (its terminal,
  // CtaExitJoin) and must have made no arrival at this phase or a later one (its waits counted
  // by cluster_phases stop before it). The phase's gate then joins the present arrivals only (an
  // exit releases nothing), and each missing thread gets a cluster exit gate (ExitGate) whose
  // scheduling obligation the well-synchronization checker discharges. Only when every CTA of the
  // cluster was lowered (class mode: the representative cluster, whose gates stand for its class's
  // clusters as its arrivals do). O(cluster threads) per incomplete phase.
  std::map<Coordinates, std::vector<ActorId>> cluster_actors;
  std::set<ClusterKey> exiting_phases;
  if (cluster_launch)
    for (const auto &actor : source.program.actors)
      if (const auto found = cluster_ctas.find(actor.cta.value()); found != cluster_ctas.end()) {
        const auto d = std::get<1>(cluster_waits.empty() ? ClusterKey{} : cluster_waits.front().key);
        if (!d[0] || !d[1] || !d[2]) break;
        Coordinates origin = found->second;
        for (int axis = 0; axis < 3; ++axis) origin[axis] = origin[axis] / d[axis] * d[axis];
        cluster_actors[origin].push_back(actor.id);
      }
  std::map<ClusterKey, std::vector<ActorId>> exiting;
  for (const auto &wait : cluster_waits) {
    auto &arrivals = cluster_arrivals[wait.key];
    if (arrivals.size() >= wait.expected || exiting_phases.contains(wait.key) || arrivals.empty()) continue;
    const auto members = cluster_actors.find(std::get<0>(wait.key));
    if (members == cluster_actors.end() || members->second.size() != wait.expected) continue;
    std::vector<ActorId> missing;
    bool exits = true;
    for (const auto actor : members->second) {
      if (arrivals.contains(actor)) continue;
      const auto phases = cluster_phases.find(actor);
      exits = exits && exit_terminals.contains(actor) &&
              (phases == cluster_phases.end() ? 0U : phases->second) <= std::get<2>(wait.key);
      missing.push_back(actor);
    }
    if (!exits || arrivals.size() + missing.size() != wait.expected) continue;
    exiting_phases.insert(wait.key);
    exiting.emplace(wait.key, std::move(missing));
  }
  for (const auto &wait : cluster_waits) {
    auto &arrivals = cluster_arrivals[wait.key];
    if (arrivals.size() != wait.expected && !exiting_phases.contains(wait.key)) {
      Diagnostic("incomplete_cluster_collective",
                 "cluster phase lacks required thread arrivals", nullptr, nullptr, Json::object(),
                 instruction_weight(wait.id));
      continue;
    }
    InstId gate;
    if (!gates.contains(wait.key)) {
      std::vector<MilestoneRef> refs;
      for (auto [actor, id] : arrivals) {
        (void)actor;
        refs.push_back(Ref(id));
      }
      auto first = refs.front().instruction;
      const auto actor = source.instruction(first).actor;
      const auto location = source.instruction(first).location;
      gate = Next();
      (void)source.append(actor, location,
                          AsyncOp{AsyncOpId(gate.value()),
                                  {{{}, std::nullopt, std::move(refs)}}},
                          {}, false);
      gates.emplace(wait.key, gate);
      replacements.emplace(first, gate);
      if (const auto found = exiting.find(wait.key); found != exiting.end())
        for (const auto missing : found->second)
          source.program.exit_gates.push_back(
              {BarrierLifetimeId(0), std::get<2>(wait.key), exit_terminals.at(missing), gate});
    } else
      gate = gates.at(wait.key);
    UniquePush(std::get<Await>(source.editInstruction(wait.id).op).requirements,
               Ref(gate));
  }
  if(!replacements.empty())for(std::size_t i=0;i<source.program.edges.size();++i) {
    const auto edge=source.program.edges[i];
    if(edge.kind==SourceEdgeKind::kProgramOrder && replacements.contains(edge.from))
      source.program.edges.edit(i).from=replacements.at(edge.from);
  }
  for (auto [from, to] : replacements)
    source.program.edges.push_back({from, to, SourceEdgeKind::kProgramOrder});
  for(const auto &dependency:shared_value_dependencies) {
    const auto write=shared_value_writes.find(dependency.write);
    const auto read=shared_value_reads.find(dependency.read);
    if(write==shared_value_writes.end() || write->second.empty() || read==shared_value_reads.end()) {
      Diagnostic("shared_constant_source_unmodeled","A shared constant's source write or consuming read has no modeled memory event.",
                 nullptr, nullptr, Json::object(),
                 units ? units->Weight(units->Linear(dependency.read.cta)) : 1);
      continue;
    }
    for(auto from:write->second)orders.push_back({"shared_constant_read_from",from,read->second,
        "The write supplying a frontend shared-memory constant must happen before its read; interfering writes are checked by memory analysis."});
  }
  // Each copy's lane writes happen before every descriptor read selected from it: one order per
  // lane write, its reads one shared target domain.
  std::map<SharedValueSite,std::vector<MilestoneRef>> tensor_map_targets;
  for(const auto &dependency:tensor_map_dependencies) {
    const auto read=shared_value_reads.find(dependency.read);
    if(read==shared_value_reads.end()) {
      Diagnostic("tensor_map_read_unmodeled","A runtime tensor map read has no modeled descriptor access.",
                 nullptr, nullptr, Json::object(), units ? units->Weight(units->Linear(dependency.read.cta)) : 1);
      continue;
    }
    tensor_map_targets[dependency.write].push_back(read->second);
  }
  for(auto &[site,targets]:tensor_map_targets) {
    const auto write=shared_value_writes.find(site);
    if(write==shared_value_writes.end() || write->second.size()!=32) {
      Diagnostic("tensor_map_source_unmodeled","A runtime tensor map's copy has no modeled write for every lane.",
                 nullptr, nullptr, Json::object(), units ? units->Weight(units->Linear(site.cta)) : 1);
      continue;
    }
    const SharedOptional<std::vector<MilestoneRef>> domain(std::move(targets));
    for(auto from:write->second)orders.push_back({"tensor_map_read_from",from,domain->front(),
        "A runtime tensor map's selected copy must happen before the TMA reads it; interfering writes are checked by memory analysis.",
        std::nullopt,domain});
  }
  ProfileCall("frontend.model.seal_families",[&]{source.program.instructions.sealThreadFamilies();});
  LoweringResult result;
  result.mma_layouts = std::move(mma_layouts);
  for (const auto &[object, begin] : tensormap_destinations) result.tensormap_destinations.push_back({object, begin});
  for (std::size_t i = 0; i < occurrence_counts.size(); ++i)
    if (occurrence_counts[i])
      counts[opcode_texts[i]] += occurrence_counts[i];
  // Class mode: every launch total weighted by class size.
  std::uint64_t cta_count = ctas, thread_count = source.program.actors.size();
  if (units) {
    cta_count = 0;
    for (const auto &[cta, sparse] : cta_occurrences) {
      const auto weight = units->Weight(cta);
      cta_count += weight;
      for (const auto &[id, count] : sparse) counts[opcode_texts[id]] += count * weight;
      // Containment members execute fewer records of some instructions (and more taken branches).
      const auto &adjust = units->ClassOf(cta).occurrence_adjust;
      if (const auto rank = units->RankOf(cta); rank < adjust.size())
        for (const auto &[id, change] : adjust[rank]) {
          if (id >= opcode_texts.size()) throw std::logic_error("internal error: CTA class bookkeeping (count change)");
          auto &total = counts[opcode_texts[id]];
          total = static_cast<std::uint64_t>(static_cast<std::int64_t>(total) + change);
        }
    }
    thread_count = 0;
    for (const auto &actor : source.program.actors) thread_count += units->Weight(actor.cta.value());
    // Members' per-CTA violation texts: the representative's CTA-free part, rendered with the
    // member's same-rank coordinates, into the same `violations` set.
    for (const auto &[cta, code, suffix] : cta_violations) {
      const auto &klass = units->ClassOf(cta);
      const auto rank = units->RankOf(cta);
      for (std::size_t i = 1; i < klass.units.size(); ++i) {
        const UnitFrame member(units->CtaCoordinates(units->units.at(klass.units[i]).ctas.at(rank)), std::nullopt);
        violations.emplace(code, "CTA " + member.Text(member.self()) + ": " + suffix);
      }
    }
  }
  result.metadata = {
      {"cta_count", cta_count},
      {"thread_count", thread_count},
      {"cluster_completion_joins", gates.size()},
      {"reached_opcodes", counts},
      {"lowered_instruction_count", source.program.instructions.size()},
      {"unsupported_occurrence_counts", errors},
      {"diagnostic_sample_count", diagnostics.size()},
      {"implementation", "cpp"}};
  result.metadata["shared_constant_propagation"]={{"read_from_dependencies",shared_value_dependencies.size()},
      {"validation","pending_backend"},{"representation","sparse_known_bytes"}};
  // Bounded integers round-tripped through shared memory (statistics; absent when none was stored).
  if(shared_bounded_writes || shared_bounded_reads) {
    result.metadata["shared_constant_propagation"]["bounded_write_sites"]=shared_bounded_writes;
    result.metadata["shared_constant_propagation"]["bounded_read_from_dependencies"]=shared_bounded_reads;
  }
  if(!source.program.exit_gates.empty()) {
    std::set<std::pair<BarrierLifetimeId,std::uint32_t>> phases;
    for(const auto &gate:source.program.exit_gates)phases.emplace(gate.barrier,gate.phase);
    result.metadata["cta_wide_exit_gates"]={{"gates",source.program.exit_gates.size()},{"phases",phases.size()}};
  }
  if(!tensor_map_dependencies.empty())
    result.metadata["runtime_tensor_maps"]={{"read_from_dependencies",tensor_map_dependencies.size()},
        {"copies",tensor_map_targets.size()},{"locations",tensormap_destinations.size()}};
  result.metadata["source_binding_storage"] = {
      {"logical_instructions", source.program.instructions.size()},
      {"stored_bindings", source.program.instructions.storedBindingCount()},
      {"binding_templates", source.program.instructions.bindingTemplateCount()},
      {"generated_memory_instances", generated_memory_instances},
      {"generated_address_rows", generated_address_rows},
      {"generated_body_rows", generated_body_rows}};
  result.metadata["source_edge_storage"] = {
      {"logical_edges",source.program.edges.size()},
      {"stored_bindings",source.program.edges.storedBindingCount()},
      {"binding_templates",source.program.edges.bindingTemplateCount()}};
  result.metadata["dependency_compression"] = Json::object();
  for (const auto &[kind, counts] : dependency_counts)
    result.metadata["dependency_compression"][kind] = {
        {"consumers", counts.consumers},
        {"original_references", counts.original_references},
        {"emitted_references", counts.emitted_references},
        {"prefix_effects", counts.prefix_effects}};
  if (!group2_results.empty()) {
    ProfileScope progress("frontend.model.group2_progress");
    bool all = true;
    std::size_t checked = 0;
    Json blocked = Json::array(), premises = Json::array();
    std::set<std::string> seen;
    for (const auto &group : group2_results) {
      auto check = CheckGroup2OptionalBlocking(source.program, group, poll);
      checked += check.checked_pairs;
      all &= check.discharged;
      for (const auto &reason : check.blocked)
        blocked.push_back(reason);
      for (const auto &premise : check.premises)
        if (seen.insert(premise).second)
          premises.push_back(premise);
    }
    result.metadata["group2_progress"] = {{"checked_pairs", checked},
                                          {"blocked", blocked},
                                          {"premises", premises}};
    if (all)
      limitations.erase("tmem_group2_optional_blocking");
  }
  if (!plans.empty() || !copy_plans.empty()) {
    ProfileScope refinement("frontend.model.refinement");
    auto outcome = Refine(source.program, orders, plans, histories, copy_plans);
    for (auto it = outcome.begin(); it != outcome.end(); ++it)
      result.metadata[it.key()] = it.value();
    for (const auto &code : outcome["discharged_codes"])
      limitations.erase(code.get<std::string>());
  }
  // Threads are lowered by cohort, not by ID: report each diagnostic's actors
  // as sorted, merged ranges.
  for (auto &diagnostic : diagnostics) {
    if (!diagnostic.contains("details") || !diagnostic["details"].contains("actor_ranges")) continue;
    auto &ranges = diagnostic["details"]["actor_ranges"];
    std::vector<std::pair<std::uint32_t, std::uint32_t>> sorted;
    for (const auto &range : ranges) sorted.emplace_back(range[0].get<std::uint32_t>(), range[1].get<std::uint32_t>());
    std::sort(sorted.begin(), sorted.end());
    Json merged = Json::array();
    for (const auto &[first, last] : sorted) {
      if (!merged.empty() && merged.back()[1].get<std::uint32_t>() + 1 >= first)
        merged.back()[1] = std::max(merged.back()[1].get<std::uint32_t>(), last);
      else merged.push_back({first, last});
    }
    ranges = std::move(merged);
  }
  result.diagnostics = std::move(diagnostics);
  result.artifact.program = std::move(source.program);
  result.artifact.addresses = UnitInterner::Release(std::move(addresses));
  result.artifact.required_orders = std::move(orders);
  for (auto &[code, message] : limitations)
    result.artifact.verification_limitations.push_back({code, message});
  for (const auto &[code, message] : violations)
    result.artifact.source_violations.push_back({code, message});
  return result;
}
ModelLowerer::ModelLowerer(const Module &m, const Function &f,
                           std::function<void()> poll, bool retain_matrix_layout,
                           bool atomics, std::size_t threads)
    : impl_(std::make_unique<Impl>(m, f, std::move(poll))) {
  impl_->retain_matrix_layout = retain_matrix_layout;
  impl_->atomics = atomics;
  impl_->threads = threads;
}
ModelLowerer::~ModelLowerer() = default;
} // namespace sentryward::frontend::ptx
