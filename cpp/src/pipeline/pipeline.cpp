#include "sentryward/pipeline/pipeline.h"

#include <algorithm>
#include <initializer_list>
#include <istream>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <type_traits>

#include <nlohmann/json.hpp>

#include "sentryward/algorithm/analysis/reachability.h"
#include "sentryward/algorithm/analysis/family_relation_query.h"
#include "sentryward/algorithm/checker/unit_quotient.h"
#include "sentryward/algorithm/checker/verifier.h"
#include "sentryward/algorithm/diagnostics/performance_profile.h"
#include "sentryward/algorithm/diagnostics/ir_size_profile.h"
#include "sentryward/algorithm/diagnostics/memory_profile.h"
#include "sentryward/algorithm/event_ir/lowering.h"
#include "sentryward/algorithm/io/report.h"
#include "sentryward/algorithm/io/source_decode.h"
#include "sentryward/algorithm/io/source_storage.h"
#include "sentryward/algorithm/memory/access.h"
#include "sentryward/algorithm/memory/family_access.h"
#include "sentryward/algorithm/source_ir/validator.h"
#include "sentryward/algorithm/source_ir/initialization_recovery.h"
#include "sentryward/algorithm/source_ir/unobserved_synchronization.h"
#include "sentryward/support/heap.h"

namespace sentryward::pipeline {
using namespace algorithm;
namespace {
using Json = nlohmann::json;

[[noreturn]] void Fail(const std::string& message) {
  throw SourceIrError(message);
}

EventId Resolve(const OriginMap& origins, MilestoneRef ref) {
  if (const auto event = origins.resolve(ref)) return *event;
  Fail("required order references an absent milestone");
}
EventId Resolve(const LoweredProgram& program, MilestoneRef ref) {
  return Resolve(program.origins(),ref);
}

Json Source(const MemoryAccess& access) {
  Json result = {{"instruction", access.instruction.value()}, {"actor", access.actor.value()},
      {"event", access.event.value()}, {"mode", access.mode == AccessMode::kRead ? "read" : "write"},
      {"bytes", access.bytes ? Json(*access.bytes) : Json(nullptr)}, {"effect_index", access.effect_index}, {"access_index", access.access_index},
      {"location", {{"file", access.location.file}, {"line", access.location.line}, {"column", access.location.column}}}};
  if (access.atomic_scope)
    result["atomic_scope"] = *access.atomic_scope == AtomicScope::kCta ? "cta" :
                              *access.atomic_scope == AtomicScope::kGpu ? "gpu" : "sys";
  if (const auto* address = std::get_if<AddressId>(&access.address)) {
    result["endpoint"] = {{"kind", "memory"}, {"address", address->value()}};
  } else {
    const auto& reg = std::get<RegisterAddress>(access.address);
    result["endpoint"] = {{"kind", "register"}, {"actor", reg.actor.value()}, {"name", reg.name}};
  }
  return result;
}

// Returns the allocator's free pages to the system (glibc). The stages after WellSync allocate
// their large arrays with mmap, which never reuses free heap pages, so the pages of a released
// structure would stay resident and count against the memory budget. O(free heap chunks).
void ReturnFreedPages(const char* stage) {
#if defined(__GLIBC__)
  ProfileCall(stage, [] { TrimHeap(); });
#else
  (void)stage;
#endif
}
using LifecycleDomain = std::map<std::size_t, MemberSet>;
struct LifecycleAnswer {
  LifecycleDomain failed;
  std::size_t count() const {
    std::size_t n=0;for(const auto& [family,members]:failed)n+=members.count();return n;
  }
};

// Required orders into a CTA's exit join (frontend CtaExitJoin), which no event follows: a source
// is ordered with the join exactly when it happens before it. One traversal from each join, in both
// directions (only the reverse one can prove anything), decides every source of every such order at
// once. A failed order records its join.
constexpr std::string_view kOwnerExitOrder="distributed_shared_access_before_owner_exit";

// No concrete source/target pair list. Source endpoints and shared target
// domains are resolved once; only family partitions form query products.
std::vector<LifecycleAnswer> CheckRequiredOrders(
    FamilyRelationQuery& reachability,const SourceArtifact& input,
    const OriginMap& lowered,Json* statistics=nullptr) {
  ProfileScope assembly("lifecycle.relation_requests");
  const auto& layout=reachability.families();
  const auto add=[&](LifecycleDomain& domain,EventId event) {
    const auto [family,member]=layout.locate(event);
    auto [it,fresh]=domain.try_emplace(family,layout.families()[family].count);
    it->second.set(member);
  };
  std::map<const void*,LifecycleDomain> target_cache;
  std::map<std::pair<InstId,const void*>,LifecycleDomain> effect_cache;
  std::vector<LifecycleAnswer> answers(input.required_orders.size());
  std::size_t endpoint_reads=0,logical_orders=0,requests=0,owner_bindings=0;
  struct Owner {std::size_t order;MemberSet left;};
  struct Pending {
    FamilyRelationBatch batch;
    std::vector<std::vector<Owner>> owners;
    std::map<std::pair<std::size_t,std::size_t>,std::vector<std::size_t>> index;
  };
  std::map<std::size_t,Pending> pending;
  const auto enqueue=[&](std::size_t owner,const LifecycleDomain& sources,
                         const LifecycleDomain& targets) {
    for(const auto& [source,left]:sources) {
      auto [entry,fresh]=pending.try_emplace(source);
      auto& p=entry->second;p.batch.source=source;
      for(const auto& [target,right]:targets) {
        if(right.empty())continue;
        auto& candidates=p.index[{target,right.hash()}];
        std::size_t q=SIZE_MAX;
        for(auto candidate:candidates)
          if(p.batch.requests[candidate].requested.front().right==right){q=candidate;break;}
        if(q==SIZE_MAX) {
          q=p.batch.requests.size();candidates.push_back(q);
          p.batch.requests.push_back({target,{MemberRelation::Rectangle(left,right)}});
          p.owners.emplace_back();++requests;assembly.nodes=requests;
        } else p.batch.requests[q].requested.front().left.unite(left);
        p.owners[q].push_back({owner,left});++owner_bindings;assembly.edges=owner_bindings;
      }
    }
  };
  const auto run=[&] {
    std::vector<FamilyRelationBatch> batch;
    std::vector<Pending*> metadata;
    const auto flush=[&] {
      if(batch.empty())return;
      // The race engine's query, with the strict forward order lifecycle requires.
      reachability.checkOrderBatch(batch,true,true);
      for(std::size_t b=0;b<batch.size();++b)
        for(std::size_t q=0;q<batch[b].requests.size();++q) {
          const auto& request=batch[b].requests[q];
          const auto& right=request.requested.front().right;
          for(const auto& owner:metadata[b]->owners[q]) {
            const auto failed=request.uncoveredTargets(&owner.left);
            if(!failed.empty()) {
              auto [it,fresh]=answers[owner.order].failed.try_emplace(request.target,right.extent());
              it->second.unite(failed);
            }
          }
        }
      batch.clear();metadata.clear();
    };
    for(auto& [source,p]:pending) {
      if(batch.size()==kMaxRelationBatchSources)flush();
      batch.push_back(std::move(p.batch));metadata.push_back(&p);
    }
    flush();pending.clear();
  };
  // Exit-join orders (kOwnerExitOrder): per join, its source members by family and order. The
  // sources of an order with effects are those effects (the conjunction); the whole operation
  // preceding the join implies each of them, so it needs no separate query.
  struct ExitSource {std::size_t order;MemberSet members;};
  struct ExitJoin {std::size_t family=0,member=0;std::map<std::size_t,std::vector<ExitSource>> sources;};
  std::map<std::uint64_t,ExitJoin> exit_joins;
  for(std::size_t i=0;i<input.required_orders.size();++i) {
    const auto& order=input.required_orders[i];
    if(order.kind.view()==kOwnerExitOrder) {
      const auto join=Resolve(lowered,order.to);++endpoint_reads;++logical_orders;
      auto [it,fresh]=exit_joins.try_emplace(join.value());
      if(fresh)std::tie(it->second.family,it->second.member)=layout.locate(join);
      LifecycleDomain sources;
      if(order.from_effects)for(auto effect:*order.from_effects) {
        add(sources,Resolve(lowered,{order.from.instruction,Milestone::kEffect,effect}));++endpoint_reads;
      } else {add(sources,Resolve(lowered,order.from));++endpoint_reads;}
      for(auto& [family,members]:sources)it->second.sources[family].push_back({i,std::move(members)});
      continue;
    }
    LifecycleDomain singleton;
    const LifecycleDomain* targets=&singleton;
    if(order.target_domain) {
      auto [it,fresh]=target_cache.try_emplace(order.target_domain.storage_identity());
      if(fresh)for(auto ref:order.targets()){add(it->second,Resolve(lowered,ref));++endpoint_reads;}
      targets=&it->second;
    } else {add(singleton,Resolve(lowered,order.to));++endpoint_reads;}
    logical_orders+=order.targets().size();
    LifecycleDomain source;add(source,Resolve(lowered,order.from));++endpoint_reads;
    enqueue(i,source,*targets);
  }
  ProfileScope domain_profile("lifecycle.request_domains");
  domain_profile.nodes=input.required_orders.size();domain_profile.edges=logical_orders;
  domain_profile.pruned=endpoint_reads;
  run();
  for(std::size_t i=0;i<input.required_orders.size();++i) {
    const auto& order=input.required_orders[i];
    if(answers[i].failed.empty() || !order.from_effects || order.kind.view()==kOwnerExitOrder)continue;
    auto [it,fresh]=effect_cache.try_emplace(
        std::make_pair(order.from.instruction,order.from_effects.storage_identity()));
    if(fresh)for(auto effect:*order.from_effects) {
      add(it->second,Resolve(lowered,{order.from.instruction,Milestone::kEffect,effect}));++endpoint_reads;
    }
    auto targets=std::move(answers[i].failed);answers[i].failed.clear();
    // An empty certified selection is a vacuous conjunction.
    enqueue(i,it->second,targets);
  }
  run();
  {
    std::vector<FamilyRelationBatch> batch;
    std::vector<const ExitJoin*> joins;
    const auto flush=[&] {
      if(batch.empty())return;
      reachability.checkOrderBatch(batch,false,true);
      for(std::size_t b=0;b<batch.size();++b) {
        const auto& join=*joins[b];
        const auto extent=layout.families()[join.family].count;
        MemberSet left(extent);left.set(join.member);
        std::size_t q=0;
        for(const auto& [family,list]:join.sources) {
          (void)family;
          const auto failed=batch[b].requests[q++].uncoveredTargets(&left);
          if(failed.empty())continue;
          for(const auto& source:list)if(failed.intersects(source.members)) {
            auto [it,fresh]=answers[source.order].failed.try_emplace(join.family,extent);
            it->second.set(join.member);
          }
        }
      }
      batch.clear();joins.clear();
    };
    for(const auto& [event,join]:exit_joins) {
      (void)event;
      if(batch.size()==kMaxRelationBatchSources)flush();
      const auto extent=layout.families()[join.family].count;
      MemberSet left(extent);left.set(join.member);
      FamilyRelationBatch query{join.family,{}};
      for(const auto& [family,list]:join.sources) {
        MemberSet right(layout.families()[family].count);
        for(const auto& source:list)right.unite(source.members);
        query.requests.push_back({family,{MemberRelation::Rectangle(left,right)}});
        ++requests;owner_bindings+=list.size();
      }
      batch.push_back(std::move(query));joins.push_back(&join);
    }
    flush();
  }
  assembly.nodes=requests;assembly.edges=owner_bindings;
  if(statistics)*statistics={{"stored_orders",input.required_orders.size()},
      {"logical_orders",logical_orders},{"family_requests",requests},
      {"owner_bindings",owner_bindings},{"endpoint_reads",endpoint_reads},
      {"concrete_pair_materializations",0}};
  return answers;
}

// A frontend value's read-from orders (required_orders of `kind`) in one address space: a
// shared-memory constant, or a runtime tensor map in global memory.
struct ReadFromValues {
  std::string_view kind, space, subject, chosen, memory, validation;
};
constexpr ReadFromValues kSharedConstants{"shared_constant_read_from","shared","A shared constant",
    "constant source","shared-memory","Shared constant validation"};
constexpr ReadFromValues kRuntimeTensorMaps{"tensor_map_read_from","global","A runtime tensor map",
    "tensor map copy","global-memory","Tensor map validation"};

// `same_value_groups`: the same-value write obligation group of each write, by access id (an event
// may carry several write accesses). Under the obligations (docs/assumptions.md, "Same-value
// writes") a write of the chosen source's group stores its bytes, so it does not intervene.
std::optional<std::string> ValidateReadFromWrites(const SourceArtifact& input,
    const PassCertificate& certificate,const OriginMap& lowered,
    HbReachability& hb,const ReadFromValues& values,
    const std::unordered_map<std::uint32_t,std::size_t>& same_value_groups) {
  ProfileScope profile("frontend_values.interference");
  const auto text=[](auto... parts){std::string result;((result+=parts),...);return result;};
  std::unordered_set<std::uint32_t> wanted;
  for(std::size_t i=0;i<input.required_orders.size();++i)
    if(input.required_orders[i].kind.view()==values.kind) {
      const auto& order=input.required_orders[i];
      wanted.insert(Resolve(lowered,order.from).value());
      for(auto target:order.targets())wanted.insert(Resolve(lowered,target).value());
    }
  if(wanted.empty())return {};
  std::unordered_map<std::uint32_t,const ConstantAddressBinding*> bindings;
  for(const auto& binding:input.addresses)bindings.emplace(binding.address.value(),&binding);
  struct Span { std::string allocation; std::uint64_t begin,end; };
  auto span=[&](const MemoryAccess& access)->std::optional<Span> {
    const auto* id=std::get_if<AddressId>(&access.address);
    if(!id || !access.bytes || !*access.bytes)return {};
    const auto found=bindings.find(id->value());
    if(found==bindings.end() || found->second->address_space!=values.space ||
        !found->second->expression.empty() || *access.bytes>UINT64_MAX-found->second->offset)return {};
    return Span{found->second->allocation,found->second->offset,found->second->offset+*access.bytes};
  };
  std::map<EventId,std::vector<MemoryAccess>> endpoints;
  auto scan=VisitMemoryAccesses(certificate.happens_before_graph.events(),input.program,
      [&](const MemoryAccess& access)->std::optional<MemoryAnalysisError> {
        if(wanted.contains(access.event.value()) && span(access))endpoints[access.event].push_back(access);
        return {};
      });
  if(!scan)return scan.error().message;
  struct Query { std::uint64_t begin,end; EventId write,read; AccessId source; };
  struct Index { std::map<std::uint64_t,std::vector<Query>> starts; std::uint64_t max_width=0; };
  std::map<std::string,Index> queries;
  for(std::size_t i=0;i<input.required_orders.size();++i) {
    if(input.required_orders[i].kind.view()!=values.kind)continue;
    const auto& order=input.required_orders[i];
    const auto write=Resolve(lowered,order.from);
    for(auto target:order.targets()) {
    const auto read=Resolve(lowered,target);bool found=false;
    for(const auto& a:endpoints[write])if(a.mode==AccessMode::kWrite)
      for(const auto& b:endpoints[read])if(b.mode==AccessMode::kRead) {
        const auto x=*span(a),y=*span(b);
        const auto begin=std::max(x.begin,y.begin),end=std::min(x.end,y.end);
        if(x.allocation!=y.allocation || begin>=end)continue;
        auto& index=queries[x.allocation]; index.max_width=std::max(index.max_width,end-begin);
        index.starts[begin].push_back({begin,end,write,read,a.id}); found=true;
      }
    if(!found)return text(values.subject,"'s supplying write and read lack resolved overlapping ",values.memory," footprints.");
    }
  }
  std::map<std::string,std::set<std::string>> queried_aliases;
  for(const auto& binding:input.addresses)
    if(binding.address_space==values.space && !binding.alias_scope.empty() && queries.contains(binding.allocation))
      queried_aliases[binding.alias_scope].insert(binding.allocation);
  // Each candidate write must be ordered before the chosen source or after its read. The checks are
  // batched (reachesBatch answers up to 64 sources per traversal) and flushed in visit order, so the
  // reported failure is the one the first failing check, or an earlier structural error, gives.
  const auto intervene=text("Another ",values.memory," write may intervene between the chosen ",values.chosen," and its read.");
  struct Pending { EventId access,write,read; };
  std::vector<Pending> pending;
  const auto flush=[&]()->bool {
    if(pending.empty())return true;
    std::vector<HbQuery> before;before.reserve(pending.size());
    for(const auto& p:pending)before.push_back({p.access,p.write});
    const auto ordered=hb.reachesBatch(before);
    std::vector<HbQuery> after;
    for(std::size_t i=0;i<pending.size();++i)if(!ordered[i])after.push_back({pending[i].read,pending[i].access});
    pending.clear();
    if(after.empty())return true;
    const auto answers=hb.reachesBatch(after);
    return std::all_of(answers.begin(),answers.end(),[](auto answer){return answer!=0;});
  };
  const auto fail=[&](const MemoryAccess& access,const std::string& message)->MemoryAnalysisError {
    return {flush()?message:intervene,access.event,access.address};
  };
  scan=VisitMemoryAccesses(certificate.happens_before_graph.events(),input.program,
      [&](const MemoryAccess& access)->std::optional<MemoryAnalysisError> {
        if(access.mode!=AccessMode::kWrite || access.bytes==0)return {};
        const auto* id=std::get_if<AddressId>(&access.address);
        if(!id)return {};
        const auto binding=bindings.find(id->value());
        if(binding==bindings.end())return fail(access,text(values.validation," found an unbound write."));
        if(binding->second->address_space!=values.space)return {};
        const auto aliases=queried_aliases.find(binding->second->alias_scope);
        if(binding->second->allocation=="unresolved" || (aliases!=queried_aliases.end() &&
            (aliases->second.size()>1 || !aliases->second.contains(binding->second->allocation))))
          return fail(access,text(values.validation," does not support writes with unresolved ",values.memory," aliasing."));
        const auto index=queries.find(binding->second->allocation);
        if(index==queries.end())return {};
        const auto region=span(access);
        if(!region)return fail(access,text(values.validation," requires a constant footprint for a potentially interfering write."));
        auto it=index->second.starts.lower_bound(region->begin>=index->second.max_width?
            region->begin-index->second.max_width+1:0);
        for(;it!=index->second.starts.end() && it->first<region->end;++it)
          for(const auto& query:it->second) {
            if(query.end<=region->begin || access.event==query.write)continue;
            if(const auto group=same_value_groups.find(access.id.value());group!=same_value_groups.end())
              if(const auto source=same_value_groups.find(query.source.value());
                  source!=same_value_groups.end() && source->second==group->second)continue;
            pending.push_back({access.event,query.write,query.read});
          }
        if(pending.size()>=(std::size_t(1)<<16) && !flush())
          return MemoryAnalysisError{intervene,access.event,access.address};
        return {};
      });
  if(!scan)return scan.error().message;
  if(!flush())return intervene;
  return {};
}

// Cross-CTA class mode: per-occurrence evidence of the quotient program stands
// for every unit of its CTA's class.
class QuotientEvidence {
 public:
  QuotientEvidence(const UnitQuotient& quotient, const SourceProgram& program)
      : quotient_(quotient), program_(program), ctas_(program.actors) {}
  // The CTA of an instruction (its actor's); instruction ids are dense in emission order.
  [[nodiscard]] std::uint32_t Cta(InstId id) const {
    if (id.value() >= program_.instructions.size()) throw std::logic_error("instruction outside the program");
    if (program_.instructions.id(id.value()) != id) throw std::logic_error("instruction ids are not dense");
    return ctas_(program_.instructions.actor(id.value()));
  }
  [[nodiscard]] std::uint64_t Weight(std::uint32_t cta) const { return quotient_.Weight(cta); }
  [[nodiscard]] const UnitQuotient& quotient() const noexcept { return quotient_; }

 private:
  const UnitQuotient& quotient_;
  const SourceProgram& program_;
  ActorCtas ctas_;
};

// The CTA of an instruction, and CTA-specific ids taken relative to their CTA (repeated entries): an
// instruction id relative to the CTA's first instruction and an actor id to its first actor, both only
// inside the run of consecutive ids that starts there (what the CTA's own lowering emitted; instructions
// appended later, such as cluster completion joins, are not relative), and a barrier lifetime id
// relative to the lowest lifetime the CTA initializes. Built on first use: one pass over instruction
// headers, plus the barrier initializers and an O(actors log actors) pass over the actors.
class CtaRelativeIds {
 public:
  static constexpr std::uint32_t kNoCta = UINT32_MAX;
  explicit CtaRelativeIds(const SourceProgram& program) : program_(program) {}
  [[nodiscard]] std::uint32_t Cta(InstId id) {
    Build();
    if (id.value() >= program_.instructions.size() || program_.instructions.id(id.value()) != id) return kNoCta;
    const auto actor = program_.instructions.actor(id.value()).value();
    return actor < actor_cta_.size() ? actor_cta_[actor] : kNoCta;
  }
  [[nodiscard]] std::optional<std::int64_t> Relative(MessageIdKind kind, std::uint32_t cta, std::uint32_t value) {
    Build();
    if (cta >= instructions_.size()) return std::nullopt;
    const auto in_range = [&](const Run& run) -> std::optional<std::int64_t> {
      if (value < run.first || value >= run.end) return std::nullopt;
      return std::int64_t(value) - run.first;
    };
    switch (kind) {
      case MessageIdKind::kInstruction: return in_range(instructions_[cta]);
      case MessageIdKind::kActor: return in_range(actors_[cta]);
      case MessageIdKind::kBarrierLifetime:
        if (barrier_base_[cta] == UINT32_MAX) return std::nullopt;
        return std::int64_t(value) - barrier_base_[cta];
      case MessageIdKind::kOther: break;
    }
    return std::nullopt;
  }

 private:
  // The run [first, end) of consecutive ids from a CTA's first one; ids are added in increasing order.
  struct Run {
    std::uint32_t first = UINT32_MAX;
    std::uint64_t end = 0;
    bool open = true;
    void Add(std::uint32_t value) {
      if (first == UINT32_MAX) {
        first = value;
        end = std::uint64_t(value) + 1;
      } else if (open && value == end) ++end;
      else open = false;
    }
  };
  void Build() {
    if (built_) return;
    built_ = true;
    std::uint32_t ctas = 0;
    for (const auto& actor : program_.actors) {
      if (actor.id.value() >= actor_cta_.size()) actor_cta_.resize(actor.id.value() + 1, kNoCta);
      actor_cta_[actor.id.value()] = actor.cta.value();
      ctas = std::max(ctas, actor.cta.value() + 1);
    }
    instructions_.assign(ctas, {});
    actors_.assign(ctas, {});
    barrier_base_.assign(ctas, UINT32_MAX);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> actors; // (id, CTA), in id order
    actors.reserve(program_.actors.size());
    for (const auto& actor : program_.actors) actors.emplace_back(actor.id.value(), actor.cta.value());
    std::sort(actors.begin(), actors.end());
    for (const auto& [id, cta] : actors) actors_[cta].Add(id);
    const auto cta_of = [&](std::size_t index) {
      const auto actor = program_.instructions.actor(index).value();
      return actor < actor_cta_.size() ? actor_cta_[actor] : kNoCta;
    };
    for (std::size_t index = 0; index < program_.instructions.size(); ++index) {
      const auto cta = cta_of(index);
      if (cta == kNoCta) continue;
      instructions_[cta].Add(program_.instructions.id(index).value());
      if (program_.instructions.holdsOperation<MBarrierInit>(index)) {
        const auto barrier = std::get<MBarrierInit>(program_.instructions[index].op).barrier.value();
        barrier_base_[cta] = std::min(barrier_base_[cta], barrier);
      }
    }
  }
  const SourceProgram& program_;
  bool built_ = false;
  std::vector<std::uint32_t> actor_cta_;
  std::vector<Run> instructions_, actors_;
  std::vector<std::uint32_t> barrier_base_;
};

// Repeated entries (docs/output-json.md "Repeated entries"), on both paths: entries of one list that
// are identical apart from the launch unit they occur in are reported once with `multiplicity` and
// `members`. Identical apart from the unit: the two CTAs have the same rank in their units, and the
// entries are equal once every CTA-specific id (an id field or an id rendered in the message) is
// taken relative to its CTA (CtaRelativeIds). An entry with a non-relative id, or without a CTA,
// stands alone. The entry shown is the occurrence in the lowest unit, with its own ids; entries are
// listed in the order of those occurrences. The list's first entry is that occurrence alone, followed
// by an entry for its other occurrences.
//
// In class mode a representative's occurrence stands for every unit of its class, so both paths group
// the same occurrences and render the same list. Where class mode cannot render the per-unit list
// exactly (a non-relative entry of a class with members, an entry without a CTA unless the analysed
// program is numbered as the per-unit one, or a shown occurrence whose CTA the analysed program numbers
// differently, UnitQuotient::NumberedAsPerUnit) it restarts per unit.
//
// Cost: each entry is keyed once (O(entry size)) and hashed; the CTA tables are built once
// for a non-empty list; members are sorted once per group: O(entries log entries) per unit, and
// O(representative entries + class sizes per group) in class mode.
class RepeatedEntries {
 public:
  struct IdField {
    const char* name;
    MessageIdKind kind;
    std::uint32_t value;
  };
  // `layout`: the launch's units (null: units are not defined and entries stay as listed);
  // `quotient`: class mode (then `layout` is it).
  RepeatedEntries(const LaunchUnits* layout, const UnitQuotient* quotient, CtaRelativeIds& ids)
      : layout_(layout), quotient_(quotient), ids_(ids) {}
  void Add(Json item, std::uint32_t cta, std::initializer_list<IdField> fields,
           const std::vector<MessageId>& message_ids = {}) {
    const auto position = next_++;
    if (!layout_) {
      groups_.push_back({std::move(item), position, 0, cta, {}});
      return;
    }
    if (cta == CtaRelativeIds::kNoCta) {
      // Without a CTA the entry cannot stand for a class, nor be checked against the per-unit numbering.
      if (quotient_ && (quotient_->Shared() || quotient_->unit_shape[1] != 1 || quotient_->unit_shape[2] != 1))
        throw UnitClassRestart{"repeated_entries"};
      groups_.push_back({std::move(item), position, 0, cta, {}});
      return;
    }
    const auto unit = layout_->UnitOf(cta);
    std::uint32_t source = unit, lowest = unit;
    if (quotient_) {
      source = quotient_->units.at(unit).klass;
      const auto &members = quotient_->classes.at(source).units;
      lowest = *std::min_element(members.begin(), members.end());
    }
    auto key = Key(item, cta, fields, message_ids);
    if (!key) {
      if (quotient_ && quotient_->Weight(cta) > 1) throw UnitClassRestart{"repeated_entries"};
      groups_.push_back({std::move(item), position, lowest, cta, {source}});
      return;
    }
    const auto [found, fresh] = index_.try_emplace(std::move(*key), groups_.size());
    if (fresh) {
      groups_.push_back({std::move(item), position, lowest, cta, {source}});
      return;
    }
    auto& group = groups_[found->second];
    group.sources.push_back(source);
    if (lowest < group.unit) {
      group.item = std::move(item);
      group.position = position;
      group.unit = lowest;
      group.cta = cta;
    }
  }
  void Render(Json& list) {
    std::sort(groups_.begin(), groups_.end(),
              [](const Group& a, const Group& b) { return a.position < b.position; });
    const auto first_member = quotient_ ? quotient_->FirstMemberUnit() : 0;
    for (auto& group : groups_) {
      if (group.sources.empty()) {
        list.push_back(std::move(group.item));
        continue;
      }
      if (quotient_ && !quotient_->NumberedAsPerUnit(group.cta, first_member))
        throw UnitClassRestart{"repeated_entries"};
      std::vector<std::uint32_t> units;
      if (quotient_)
        for (const auto klass : group.sources) {
          const auto& members = quotient_->classes.at(klass).units;
          units.insert(units.end(), members.begin(), members.end());
        }
      else units = std::move(group.sources);
      std::sort(units.begin(), units.end());
      if (list.empty()) {
        // The shown occurrence alone, then its other occurrences.
        list.push_back(group.item);
        units.erase(std::lower_bound(units.begin(), units.end(), group.unit));
        if (units.empty()) continue;
      } else if (units.size() == 1) {
        list.push_back(std::move(group.item));
        continue;
      }
      group.item["multiplicity"] = units.size();
      auto runs = Json::array();
      for (std::size_t i = 0; i < units.size();) {
        std::size_t j = i;
        while (j + 1 < units.size() && units[j + 1] <= units[j] + 1) ++j;
        runs.push_back({units[i], units[j]});
        i = j + 1;
      }
      group.item["members"] = std::move(runs);
      list.push_back(std::move(group.item));
    }
  }

 private:
  struct Group {
    Json item;
    std::size_t position;
    std::uint32_t unit, cta;
    std::vector<std::uint32_t> sources; // units, or classes in class mode; empty: never merged
  };
  // The entry with its CTA-specific ids relative to `cta`, prefixed by the CTA's rank; none when an id
  // is not relative.
  std::optional<std::string> Key(const Json& item, std::uint32_t cta, std::initializer_list<IdField> fields,
                                 const std::vector<MessageId>& message_ids) {
    Json relative = item;
    for (const auto& field : fields) {
      const auto value = ids_.Relative(field.kind, cta, field.value);
      if (!value) return std::nullopt;
      relative[field.name] = *value;
    }
    if (!message_ids.empty()) {
      const auto& text = item.at("message").get_ref<const std::string&>();
      std::string message;
      std::size_t at = 0;
      for (const auto& id : message_ids) {
        const auto value = ids_.Relative(id.kind, cta, id.value);
        if (!value || id.begin < at || id.begin + id.size > text.size()) return std::nullopt;
        message.append(text, at, id.begin - at);
        message += '\x1f';
        message += std::to_string(static_cast<int>(id.kind)) + ':' + std::to_string(*value);
        message += '\x1f';
        at = id.begin + id.size;
      }
      message.append(text, at);
      relative["message"] = std::move(message);
    }
    return std::to_string(layout_->RankOf(cta)) + ' ' + relative.dump(-1, ' ', false, Json::error_handler_t::replace);
  }
  const LaunchUnits* layout_;
  const UnitQuotient* quotient_;
  CtaRelativeIds& ids_;
  std::size_t next_ = 0;
  std::vector<Group> groups_;
  std::unordered_map<std::string, std::size_t> index_;
};

template <typename Input>
std::string Analyze(Input&& source, bool verify, MemoryRaceOptions memory_options,
                    const PtxAssumptions& assumptions, ReachabilityOptions reachability_options,
                    std::optional<double> wellsync_timeout_seconds,
                    const VerifiedProgramObserver& on_verified,
                    const MemoryInputProvider& memory_input = {},
                    std::string_view established_verdict = {}) {
  ProfileSession profile_session(false);
  ProfileScope native_profile("native.total");
  Json report{{"schema", "spverify.native-result/v1"}, {"mode", verify ? "verify" : "validate"}};
  bool report_rendered = false;
  bool decoding_source_ir = true;
  // The memory check's duplicate TMA store warning count once its findings are recorded
  // (RenderReport: whether duplicate_tma_store_benign was triggered).
  std::optional<std::size_t> duplicate_tma_store_warning_count;
  const auto render = [&] { return RenderReport(report, duplicate_tma_store_warning_count); };
  try {
    SourceArtifact input;
    if constexpr (std::is_same_v<std::remove_cvref_t<Input>, SourceArtifact>) {
      input = std::forward<Input>(source);
      ValidateRequiredEffectGroups(input, !memory_input);
    } else {
      auto parsed = ProfileCall("input.parse", [&] { return ParseSourceArtifact(std::forward<Input>(source)); });
      if (parsed.root.value("status", "") == "unsupported") {
        report["status"] = "event_view_unsupported";
        report["diagnostics"] = parsed.root.at("diagnostics");
        return render();
      }
      input = ProfileCall("input.decode", [&] { return DecodeSourceArtifact(std::move(parsed)); });
    }
    decoding_source_ir = false;
    OverridePtxAssumptions(input.semantic_assumptions, assumptions);
    report["frontend_assumptions"] = Json::parse(input.frontend_assumptions_json);
    report["mma_operand_ordering"] = Json::parse(input.mma_operand_ordering_json);
    report["semantic_assumptions"] = input.semantic_assumptions;
    const auto address_invariants = Json::parse(input.address_invariants_json);
    report["address_model"] = {{"kind", "symbolic"}, {"layers", {0, 2}},
        {"solver", SymbolicAddressModel::SolverName()},
        {"solver_rlimit", input.address_solver.rlimit},
        {"address_invariants", address_invariants}};
    report["assumption_dependent"] = !address_invariants.empty() ||
        report["frontend_assumptions"].contains("tensor_properties") ||
        std::any_of(input.semantic_assumptions.begin(), input.semantic_assumptions.end(),
                    [](const auto& item) { return item.second; });
    memory_options.warn_duplicate_tma_stores = input.semantic_assumptions.at("duplicate_tma_store_benign");
    std::optional<QuotientEvidence> units;
    if (memory_options.units) units.emplace(*memory_options.units, input.program);
    // Repeated entries are reported per launch unit on both paths (RepeatedEntries).
    const LaunchUnits* launch_units = memory_options.units ? memory_options.units : memory_options.launch_units;
    CtaRelativeIds relative_ids(input.program);
    auto recovery = ProfileCall("input.recover_initializers", [&] { return RecoverDuplicateInitializers(input.program); });
    report["warnings"] = Json::array();
    if (recovery.applied()) {
      report["analysis_target"] = "recovered_program";
      report["recovery_policy"] = "last_ordered_init";
      std::unordered_set<std::uint32_t> replaced;
      RepeatedEntries warnings(launch_units, memory_options.units, relative_ids);
      for (const auto& warning : recovery.warnings) {
        replaced.insert(warning.replaced_instruction.value());
        Json item{
            {"code", "duplicate-barrier-initialization"},
            {"message", "Earlier initialization is ignored; the last program-ordered initialization is retained. Analysis applies to the recovered program."},
            {"barrier", warning.barrier.value()},
            {"replaced_instruction", warning.replaced_instruction.value()},
            {"retained_instruction", warning.retained_instruction.value()},
            {"replaced_location", LocationJson(warning.replaced_location)},
            {"retained_location", LocationJson(warning.retained_location)},
            {"replaced_expected_arrivals", warning.replaced_expected_arrivals},
            {"retained_expected_arrivals", warning.retained_expected_arrivals}};
        warnings.Add(std::move(item), relative_ids.Cta(warning.replaced_instruction),
                     {{"barrier", MessageIdKind::kBarrierLifetime, warning.barrier.value()},
                      {"replaced_instruction", MessageIdKind::kInstruction, warning.replaced_instruction.value()},
                      {"retained_instruction", MessageIdKind::kInstruction, warning.retained_instruction.value()}});
      }
      warnings.Render(report["warnings"]);
      // A replaced init's Issue and Complete denote the same event.
      std::map<const void*,SharedOptional<std::vector<MilestoneRef>>> rewritten_targets;
      for (auto& order : input.required_orders) {
        const auto rewrite=[&](MilestoneRef& ref) {
          if (ref.milestone == Milestone::kIssue && ref.effect_index == 0 &&
              replaced.contains(ref.instruction.value())) {
            ref.milestone = Milestone::kComplete;
          }
        };
        rewrite(order.from);rewrite(order.to);
        if(order.target_domain) {
          auto [it,fresh]=rewritten_targets.try_emplace(order.target_domain.storage_identity());
          if(fresh) {
            auto refs=*order.target_domain;
            for(auto& ref:refs)rewrite(ref);
            it->second=std::move(refs);
          }
          order.target_domain=it->second;
        }
      }
    }
    const auto& diagnostics = recovery.diagnostics;
    if (!diagnostics.empty()) {
      report["status"] = "invalid_event_view";
      report["stage"] = "event_view_validation";
      report["reason"] = ToString(diagnostics.front().code);
      report["diagnostics"] = Json::array();
      RepeatedEntries entries(launch_units, memory_options.units, relative_ids);
      for (const auto& diagnostic : diagnostics) {
        Json item{{"code", ToString(diagnostic.code)}, {"message", diagnostic.message}};
        if (!diagnostic.instruction) {
          entries.Add(std::move(item), CtaRelativeIds::kNoCta, {}, diagnostic.message_ids);
          continue;
        }
        item["instruction"] = diagnostic.instruction->value();
        entries.Add(std::move(item), relative_ids.Cta(*diagnostic.instruction),
                    {{"instruction", MessageIdKind::kInstruction, diagnostic.instruction->value()}},
                    diagnostic.message_ids);
      }
      entries.Render(report["diagnostics"]);
      return render();
    }
    auto unobserved = ProfileCall("input.eliminate_unobserved_synchronization",
                                  [&] { return EliminateUnobservedSynchronization(input.program, std::exchange(recovery.validated, std::nullopt)); });
    if (!unobserved.eliminated.empty()) {
      // Per site and barrier; class-mode counts include every unit of the class.
      std::map<std::tuple<std::string, std::uint32_t, bool, std::uint32_t>, std::uint64_t> sites;
      for (const auto& arrivals : unobserved.eliminated)
        sites[{arrivals.location.file.str(), arrivals.location.line,
               arrivals.kind == EliminatedBarrierKind::kNamed, arrivals.barrier.value()}] +=
            arrivals.count * (units ? units->Weight(units->Cta(arrivals.first)) : 1);
      auto& eliminated = report["eliminated_synchronization"] = Json::array();
      for (const auto& [site, count] : sites) {
        const auto& [file, line, named, barrier] = site;
        eliminated.push_back({{"file", file}, {"line", line}, {"barrier_kind", named ? "named" : "mbarrier"},
                              {"barrier", barrier}, {"count", count}});
      }
      for (auto& order : unobserved.initialization_orders) {
        const auto first = order.uses.front();
        input.required_orders.push_back({"barrier_initialization_before_use",
            {order.initializer, Milestone::kComplete}, first,
            "Every operation on the mbarrier must start after its initialization.", std::nullopt,
            std::move(order.uses)});
      }
    }
    ProfileCall("input.compact_source", [&] { CompactSourceStorage(input); });
    ReportRecordGraphSize("source.after_recovery", input.program.instructions, input.program.edges);
    ReportSourceMemory(input, "input.after_recovery");
    std::unique_ptr<SymbolicAddressModel> model;
    std::optional<MemoryAccessRecords> compute_accesses;
    // The address bindings and the compute accesses bound to them (once).
    const auto bind_accesses = [&](const EventRecords& events) {
      if (compute_accesses) return;
      if (memory_input) input.addresses = memory_input();
      ValidateRequiredEffectGroups(input);
      std::unordered_set<std::uint32_t> addresses;
      addresses.reserve(input.addresses.size());
      for (const auto& binding : input.addresses) addresses.insert(binding.address.value());
      auto bound = ProfileCall("memory.bind_compute_accesses", [&] {
        return ExtractMemoryAccesses(events, input.program);
      });
      if (!bound) Fail(bound.error().message);
      compute_accesses.emplace(std::move(bound).value());
      ProfileCall("memory.validate_bindings", [&] {
        for (const auto& access : *compute_accesses) {
          if (const auto* address = std::get_if<AddressId>(&access.address);
              access.bytes != 0 && address && !addresses.contains(address->value()))
            Fail("memory access has no address binding");
        }
      });
      report["counts"]["memory_accesses"] = compute_accesses->size();
    };
    const auto prepare_memory = [&](const EventRecords& events) -> SymbolicAddressModel& {
      if (!model) {
        ProfileScope memory_profile("memory.prepare");
        bind_accesses(events);
        model = std::make_unique<SymbolicAddressModel>(
            input.addresses, input.address_invariants_json, input.address_solver, 4096,
            input.tensor_properties_json, input.table_atoms_json);
        ReportAddressMemory(model->constantModel(), "memory.address_model");
        if (const auto error = model->validate()) Fail(error->message);
      }
      return *model;
    };
    std::optional<LoweredProgram> prepared;
    {
      ProfileScope metadata_profile("input.metadata");
      // Compaction keeps every value, so a validation from before it still holds.
      auto lowered = ProfileCall("input.metadata_lower", [&] {
        return unobserved.validated ? Lowerer{}.run(*unobserved.validated) : Lowerer{}.run(input.program); });
      if (!lowered) Fail(lowered.error().message);
      prepared.emplace(std::move(lowered).value());
      // Validate endpoint domains without ever constructing their pair product.
      std::unordered_set<const void*> checked_domains;
      for(const auto& order:input.required_orders) {
        (void)Resolve(*prepared,order.from);
        if(order.target_domain && !checked_domains.insert(order.target_domain.storage_identity()).second)continue;
        if(order.targets().empty() || order.targets().front()!=order.to)
          Fail("invalid required-order target domain");
        for(auto ref:order.targets())(void)Resolve(*prepared,ref);
      }
      const auto& graph = prepared->graph();
      report["counts"] = {{"threads", input.program.actors.size()}, {"instructions", input.program.instructions.size()},
          {"events", graph.eventCount()}, {"edges", graph.edgeCount()}};
    }
    std::size_t logical_required_orders=0;
    for(const auto& order:input.required_orders)logical_required_orders+=order.targets().size();
    report["required_orders"] = logical_required_orders;
    report["required_order_domains"] = input.required_orders.size();
    report["synchronization_input"] = {{"kind", "ordering_endpoints"},
        {"memory_address_payloads", false}, {"compute_access_binding", "after_happens_before"}};
    const auto shared_value_orders=std::count_if(input.required_orders.begin(),input.required_orders.end(),
        [](const auto& order){return order.kind.view()==kSharedConstants.kind;});
    if(shared_value_orders)report["frontend_value_validation"]={{"status","pending"},{"required_orders",shared_value_orders}};
    const auto tensor_map_orders=std::count_if(input.required_orders.begin(),input.required_orders.end(),
        [](const auto& order){return order.kind.view()==kRuntimeTensorMaps.kind;});
    if(tensor_map_orders)report["tensor_map_validation"]={{"status","pending"},{"required_orders",tensor_map_orders}};
    ReportRecordGraphSize("event.ready", prepared->graph().events(), prepared->graph().edges());
    ReportGraphMemory(*prepared, "input.graph_ready");
    report["verification_limitations"] = Json::array();
    for (const auto& limitation : input.verification_limitations) {
      report["verification_limitations"].push_back({{"code", limitation.code}, {"message", limitation.message}});
    }
    report["source_violations"] = Json::array();
    for (const auto& violation : input.source_violations) {
      report["source_violations"].push_back({{"code", violation.code}, {"message", violation.message}});
    }
    if (!verify) {
      if (memory_input) throw std::logic_error("Deferred memory input requires verification");
      (void)prepare_memory(prepared->graph().events());
      report["status"] = "validated";
      return render();
    }
    if (!input.verification_limitations.empty()) {
      report["status"] = "event_view_incomplete";
      report["stage"] = "event_view_construction";
      report["reason"] = input.verification_limitations.front().code;
      return render();
    }
    CheckerOptions checker_options;
    checker_options.reachability = reachability_options;
    checker_options.timeout_seconds = wellsync_timeout_seconds;
    auto synchronization = WellSyncChecker{}.RunPrepared(input.program, *prepared, checker_options);
    auto lifecycle_origins=std::move(*prepared).takeOrigins();
    prepared.reset();
    // Nothing after WellSync reads a passed certificate's reference trace: its HB graph keeps the
    // trace order, and the required orders, the memory check and the value stage's serialization
    // read only the graph. Release it with the lowered program.
    if (auto* certificate = synchronization.certificate()) certificate->reference = ReferenceTrace{};
    ReturnFreedPages("sync.return_freed_pages");
    if (synchronization.passed() && !input.source_violations.empty()) {
      report["status"] = "source_lifecycle_violation";
      report["stage"] = "lifecycle_check";
      report["reason"] = input.source_violations.front().code;
      return render();
    }
    if (!established_verdict.empty()) {
      // The established verdict covers lifecycle, races and the frontend value validations of
      // this program; its certificate orders the value side's memory actions.
      if (!on_verified || !synchronization.passed())
        throw std::logic_error("internal error: CTA class bookkeeping (the kept class-mode synchronization verdict "
                               "does not hold for the per-unit program)");
      const auto& certificate = *synchronization.certificate();
      bind_accesses(certificate.happens_before_graph.events());
      MemoryRaceResult memory;
      memory.search_complete = true;
      memory.duplicate_write_groups_complete = true;
      std::string kept(established_verdict);
      (void)on_verified(input, certificate, memory, *compute_accesses, kept);
      return kept;
    }
    VerificationResult result{std::move(synchronization), std::nullopt, std::nullopt};
    std::optional<StaticHbQueries> static_hb;
    if (result.synchronization.passed())
      static_hb.emplace(result.synchronization.certificate()->happens_before_graph,
          memory_options.reachability, memory_options.reachability_factory);
    const auto record_hb = [&](const char* stage, const HbReachabilityStats& before) {
      const auto stats = HbStatsSince(static_hb->stats(), before);
      report["hb_queries"][stage] = {{"algorithm", std::string(static_hb->name())},
          {"queries", stats.queries}, {"filtered_queries", stats.filtered_queries},
          {"batches", stats.batches}, {"edge_visits", stats.edge_visits},
          {"cache_hits", stats.cache_hits}, {"dfs_queries", stats.dfs_queries},
          {"shared_peak_index_bytes", stats.peak_index_bytes}};
    };
    if (result.synchronization.passed() && !input.required_orders.empty()) {
      ProfileScope required_profile("lifecycle.required_orders");
      const auto relation_before=static_hb->relations().stats();
      Json request_stats;
      const auto ordered = CheckRequiredOrders(static_hb->relations(), input, lifecycle_origins, &request_stats);
      const auto relation_after=static_hb->relations().stats();
      report["hb_queries"]["required_orders"]={{"algorithm","member-relations"},
          {"batches",relation_after.traversals-relation_before.traversals},
          {"edge_visits",relation_after.relation_visits-relation_before.relation_visits},
          {"member_enumerations",relation_after.member_enumerations-relation_before.member_enumerations},
          {"request_construction",std::move(request_stats)}};
      Json unresolved = Json::array();
      // Only witnesses are capped: the check and classification still cover every
      // requirement, but reporting does not materialize every failed relation.
      constexpr std::size_t failure_sample_limit = 32;
      constexpr std::size_t effect_sample_limit = 32;
      std::size_t failure_count = 0;
      bool shared_value_unproven=false,tensor_map_unproven=false;
      std::map<std::string,Json> lifecycle_diagnostics;
      const auto code_of=[](const std::string& kind) -> std::string {
        return kind=="access_completion_before_dealloc"?"access_completion_before_deallocation_not_proven":
            kind=="mbarrier_final_invalidation"?"barrier_completion_before_invalidation_not_proven":
            kind=="allocation_before_dealloc"?"allocation_before_deallocation_not_proven":
            kind=="tmem_group2_access_before_dealloc"?"paired_access_completion_before_deallocation_not_proven":
            kind==kSharedConstants.kind?"shared_constant_dependency_unproven":
            kind==kRuntimeTensorMaps.kind?"tensor_map_version_unproven":kind+"_not_proven";
      };
      // The witness of failed required order `index`: its first failed target.
      const auto failed_order_witness=[&](std::size_t index) {
        const auto& order=input.required_orders[index];
        const auto& [family,members]=*ordered[index].failed.begin();
        const auto& f=static_hb->relations().families().families()[family];
        const auto event=EventId(f.first.value()+f.stride*members.first());
        const auto target=lifecycle_origins.origin(event);
        if(!target)throw std::logic_error("required-order witness lacks source origin");
        // Each endpoint's source location (debug line when present, else PTX line) and PTX site.
        const auto site=[&](InstId id) {
          const auto instruction=input.program.instructions[id.value()];
          Json out={{"location",LocationJson(instruction.location)}};
          if(instruction.ptx_origin)out["ptx"]={{"instruction_index",instruction.ptx_origin->instruction_index},
              {"occurrence",instruction.ptx_origin->occurrence},{"opcode",instruction.ptx_origin->opcode.str()}};
          return out;
        };
        Json witness={{"kind",order.kind.str()},{"message",order.message.str()},
          {"from_instruction",order.from.instruction.value()},{"to_instruction",target->value()},
          {"from_site",site(order.from.instruction)},{"to_site",site(*target)},
          {"failed_target_count",ordered[index].count()}};
        if(order.from_effects) {
          auto effects=Json::array();
          const auto count=order.from_effects->size();
          for(std::size_t i=0;i<std::min(count,effect_sample_limit);++i)effects.push_back((*order.from_effects)[i]);
          witness["from_effects"]=std::move(effects);
          witness["from_effects_count"]=count;
          witness["from_effects_truncated"]=count>effect_sample_limit;
        }
        return witness;
      };
      // Class mode: a failed order of a representative CTA fails in every unit of its class
      // (counts weighted; samples drawn from that expansion in the per-unit path's order).
      std::vector<std::pair<std::size_t,std::uint32_t>> class_failures; // (order, its CTA)
      for (std::size_t index = 0; index < input.required_orders.size(); ++index) {
        const auto& order = input.required_orders[index];
        if (const auto failed=ordered[index].count()) {
          const auto kind=order.kind.str();
          const std::string code=code_of(kind);
          auto& diagnostic=lifecycle_diagnostics[code];
          if(diagnostic.is_null())diagnostic={{"code",code},{"stage","lifecycle_check"},{"message",order.message.str()},
             {"details",{{"constraint",kind},{"count",0},{"witnesses",Json::array()}}}};
          auto& evidence=diagnostic["details"];
          shared_value_unproven|=order.kind.view()==kSharedConstants.kind;
          tensor_map_unproven|=order.kind.view()==kRuntimeTensorMaps.kind;
          if(units) {
            const auto cta=units->Cta(order.from.instruction);
            const auto weight=units->Weight(cta);
            failure_count+=failed*weight;
            evidence["count"]=evidence["count"].get<std::size_t>()+failed*weight;
            class_failures.emplace_back(index,cta);
            continue;
          }
          failure_count+=failed;
          evidence["count"]=evidence["count"].get<std::size_t>()+failed;
          if(evidence["witnesses"].size()<failure_sample_limit || unresolved.size()<failure_sample_limit) {
            auto witness=failed_order_witness(index);
            if(unresolved.size()<failure_sample_limit)unresolved.push_back(witness);
            if(evidence["witnesses"].size()<failure_sample_limit)evidence["witnesses"].push_back(std::move(witness));
          }
          evidence["witnesses_truncated"]=evidence["count"].get<std::size_t>()>evidence["witnesses"].size();
        }
      }
      if(units && !class_failures.empty()) {
        // The expansion in the per-unit path's order: orders emitted while a CTA was lowered, CTA by CTA in launch
        // order (each CTA's are its representative CTA's), then those emitted at Finish, unit by unit.
        // Each instance carries the representative's witness (its numbering). Bounded: it stops once
        // every sample list is full.
        const auto& q=units->quotient();
        std::map<std::uint32_t,std::vector<std::size_t>> by_cta, by_unit;
        for(const auto& [index,cta]:class_failures)
          (index<q.add_time_orders?by_cta[cta]:by_unit[q.UnitOf(cta)]).push_back(index);
        std::map<std::size_t,Json> witnesses;
        std::size_t open=1+lifecycle_diagnostics.size();
        const auto emit=[&](std::size_t index) {
          auto [cached,fresh]=witnesses.try_emplace(index);
          if(fresh)cached->second=failed_order_witness(index);
          // Appends to a sample list; filling it closes one of the open lists.
          const auto sample=[&](Json& list) {
            if(list.size()>=failure_sample_limit)return;
            list.push_back(cached->second);
            if(list.size()==failure_sample_limit)--open;
          };
          sample(unresolved);
          sample(lifecycle_diagnostics[code_of(input.required_orders[index].kind.str())]["details"]["witnesses"]);
          return open!=0;
        };
        bool more=true;
        for(std::uint32_t cta=0;more && cta<q.grid[0]*q.grid[1]*q.grid[2];++cta)
          if(const auto found=by_cta.find(q.RepresentativeCta(cta));found!=by_cta.end())
            for(const auto index:found->second)if(!(more=emit(index)))break;
        for(std::uint32_t unit=0;more && unit<q.units.size();++unit)
          if(const auto found=by_unit.find(q.classes.at(q.units[unit].klass).units.front());found!=by_unit.end())
            for(const auto index:found->second)if(!(more=emit(index)))break;
        for(auto& [code,diagnostic]:lifecycle_diagnostics) {
          auto& evidence=diagnostic["details"];
          evidence["witnesses_truncated"]=evidence["count"].get<std::size_t>()>evidence["witnesses"].size();
        }
      }
      if (failure_count != 0) {
        report["diagnostics"]=Json::array();
        for(auto& [code,diagnostic]:lifecycle_diagnostics)report["diagnostics"].push_back(std::move(diagnostic));
        report["failed_required_orders_count"] = failure_count;
        report["failed_required_orders_sample_limit"] = failure_sample_limit;
        report["failed_required_orders_truncated"] = failure_count > unresolved.size();
        report["status"] = shared_value_unproven || tensor_map_unproven?"shared_memory_value_unproven":"unsafe_lifecycle";
        report["error"] = {{"code",report["diagnostics"].front()["code"]},
                           {"message",report["diagnostics"].front()["message"]}};
        if(shared_value_unproven) {
          report["reason"]="shared_constant_dependency_unproven";
          report["frontend_value_validation"]["status"]="unproven";
        }
        if(tensor_map_unproven) {
          if(!shared_value_unproven)report["reason"]="tensor_map_version_unproven";
          report["tensor_map_validation"]["status"]="unproven";
        }
        report["failed_required_orders"] = std::move(unresolved);
        return render();
      }
    }
    if(!shared_value_orders && !tensor_map_orders)lifecycle_origins=OriginMap{};
    if (result.synchronization.passed()) {
      auto& memory_model = prepare_memory(result.synchronization.certificate()->happens_before_graph.events());
      const auto before = static_hb->stats();
      auto families = ProfileCall("memory.bind_compute_families", [&] {
        return BindMemoryAccessFamilies(result.synchronization.certificate()->happens_before_graph.events(), *compute_accesses);
      });
      ReturnFreedPages("memory.return_freed_pages");
      auto memory = ProfileCall("memory.check", [&] { return MemoryRaceChecker{}.RunWithAccesses(
          input.program, *result.synchronization.certificate(), *compute_accesses, families,
          memory_model, memory_options, &*static_hb); });
      record_hb("memory", before);
      if (memory) result.memory = std::move(memory.value());
      else result.memory_error = memory.error();
    }
    switch (result.status()) {
      case VerificationStatus::kSynchronizationRejected:
        report["status"] = "not_wellsynced";
        break;
      case VerificationStatus::kUnsupported: report["status"] = "unsupported"; break;
      case VerificationStatus::kInvalidInput: report["status"] = "invalid_event_view"; break;
      case VerificationStatus::kRaceFound:
        report["status"] = "potential_race";
        report["diagnostics"]=Json::array({{{"code","conflicting_accesses_unordered"},{"stage","memory_check"},
          {"message","Conflicting accesses have no proven required ordering"},
          {"details",{{"witnesses_path","races"},{"count",result.memory->race_count}}}}});
        break;
      case VerificationStatus::kRaceFree: report["status"] = "race_free"; break;
      case VerificationStatus::kUnresolved: report["status"] = "memory_analysis_inconclusive"; break;
    }
    if (const auto* diagnostic = result.synchronization.invalidInput()) report["message"] = diagnostic->message;
    if (const auto* diagnostic = result.synchronization.unsupported()) {
      report["message"] = diagnostic->message;
      if (const auto code = UnsupportedReasonCode(diagnostic->reason); !code.empty())
        report["reason"] = std::string(code);
    }
    if (result.memory_error) report["message"] = result.memory_error->message;
    if (const auto* rejection = result.synchronization.rejection()) {
      WriteRejectionReport(report, *rejection, result.synchronization.rejectionContext(), input.program);
    }
    const auto finding_json = [](const RaceFinding& race) {
      Json finding{{"first", Source(race.first)}, {"second", Source(race.second)},
          {"overlap", race.overlap.description}};
      if (race.overlap.constant_region) {
        const auto& region = *race.overlap.constant_region;
        finding["region"] = {{"address_space", region.address_space}, {"allocation", region.allocation},
                             {"offset", region.offset}, {"bytes", region.bytes}};
      }
      return finding;
    };
    if (result.memory) {
      report["races"] = Json::array();
      for (const auto& race : result.memory->races) {
        report["races"].push_back(finding_json(race));
      }
      if (const auto& cross = result.memory->cross_unit_race; cross && !report["races"].empty()) {
        // Cross-CTA class mode: the representatives' accesses, translated into these units.
        report["races"][0]["cross_unit"] = {{"first_unit", cross->first_unit}, {"first_cta", cross->first_cta},
            {"second_unit", cross->second_unit}, {"second_cta", cross->second_cta},
            {"allocation", cross->allocation}, {"first_delta", cross->first_delta},
            {"second_delta", cross->second_delta}};
      }
      for (const auto& warning : result.memory->duplicate_tma_store_warnings) {
        Json finding = finding_json(warning);
        finding["code"] = "duplicate-tma-store";
        finding["message"] = "Unordered same-warp TMA writes have matching copy footprints and PTX site-visit indices. Value equality is not proven; analysis continues with all accesses retained.";
        report["warnings"].push_back(std::move(finding));
      }
      report["warning_count"] = result.memory->warning_count;
      duplicate_tma_store_warning_count = result.memory->warning_count;
      report["race_count"] = result.memory->race_count;
      report["race_samples_truncated"] = result.memory->race_count > result.memory->races.size();
      report["warning_samples_truncated"] = result.memory->warning_count >
          result.memory->duplicate_tma_store_warnings.size();
      // Undecided until the value analysis settles them (below); moot after a race.
      if (result.status() == VerificationStatus::kRaceFree && result.memory->search_complete &&
          !result.memory->same_value_write_groups.empty()) {
        std::size_t writes = 0;
        for (const auto& group : result.memory->same_value_write_groups) writes += group.size();
        report["same_value_writes"] = {{"status", "pending"},
            {"groups", result.memory->same_value_write_groups.size()}, {"writes", writes},
            {"site_pairs", result.memory->same_value_write_count}, {"warnings", 0}};
      }
      report["unresolved_count"] = result.memory->unresolved_count;
      if (!result.memory->unresolved.empty()) {
        const auto& pair = result.memory->unresolved.front();
        report["reason"] = pair.code;
        report["message"] = pair.reason;
        report["details"]={{"witness_path","unsupported_memory_pair"}};
        report["unsupported_memory_pair"] = {
            {"first", Source(pair.first)}, {"second", Source(pair.second)},
            {"reason", pair.reason}};
        for (const auto& [name, access] : {
                 std::pair{"first", &pair.first}, std::pair{"second", &pair.second}}) {
          const auto* address = std::get_if<AddressId>(&access->address);
          if (!address) continue;
          for (const auto& binding : input.addresses) {
            if (binding.address != *address) continue;
            auto& endpoint = report["unsupported_memory_pair"][name]["endpoint"];
            endpoint["allocation"] = binding.allocation;
            endpoint["address_space"] = binding.address_space;
            if (!binding.expression.empty()) {
              endpoint["expression"] = Json::parse(binding.expression);
              // The reason comes from the address solver, not expression presence.
            }
            break;
          }
        }
        report["memory_analysis_complete"] = false;
      }
      report["search_complete"] = result.memory->search_complete;
      const auto& hb = result.memory->reachability_stats;
      report["memory_analysis"] = {
          {"exhaustive", memory_options.exhaustive},
          {"strategy", result.memory->search_strategy},
          {"candidate_generation_fallback", result.memory->candidate_generation_fallback},
          {"hb_algorithm", result.memory->reachability_algorithm},
          {"address_candidates", result.memory->address_candidates},
          {"unordered_candidates_examined", result.memory->candidates_examined},
          {"overlap_queries", result.memory->overlap_queries},
          {"hb_queries", hb.queries}, {"hb_filtered_queries", hb.filtered_queries},
          {"hb_cache_hits", hb.cache_hits},
          {"hb_batches", hb.batches}, {"hb_edge_visits", hb.edge_visits},
          {"hb_peak_index_bytes", hb.peak_index_bytes}, {"hb_dfs_queries", hb.dfs_queries},
          {"hb_query_seconds", result.memory->reachability_seconds}};
      const auto address = model->stats();
      if(result.memory->family_stats) {
        const auto& family=*result.memory->family_stats;
        report["memory_analysis"]["family_analysis"]={
          {"logical_accesses",family.logical_accesses},{"access_families",family.access_families},
          {"candidate_relations",family.candidate_relations},{"affine_member_rows",family.affine_member_rows},
          {"hb_member_enumerations",family.hb_member_enumerations},{"hb_frontier_pieces",family.hb_frontier_pieces}};
      }
      report["memory_analysis"]["address_model"] = {
          {"refined_pairs", address.refined}, {"cache_hits", address.cache_hits},
          {"layer0_disjoint", address.layer0_disjoint}, {"ground_disjoint", address.ground_disjoint},
          {"ground_overlap", address.ground_overlap}, {"congruence_disjoint", address.congruence_disjoint},
          {"injective_disjoint", address.injective_disjoint}, {"solver_queries", address.solver_queries},
          {"solver_unsat", address.solver_unsat}, {"solver_sat", address.solver_sat},
          {"solver_unknown", address.solver_unknown}};
      // Pair queries retried with a doubled SMT budget, reported only when some were.
      if (address.solver_retried_queries) {
        report["memory_analysis"]["address_model"]["solver_retried_queries"] = address.solver_retried_queries;
        report["memory_analysis"]["address_model"]["solver_unknown_retries"] = address.solver_unknown_retries;
      }
      if (result.memory->candidate_generation_fallback) {
        report["memory_analysis"]["strategy_note"] = {
            {"code", "memory_conflict_candidate_generation_unavailable"},
            {"message", kMemoryCandidateFallback}};
      }
      if (result.memory->first_race_seconds) {
        report["memory_analysis"]["first_race_seconds"] = *result.memory->first_race_seconds;
      }
      if (memory_options.continue_after_race) {
        report["race_count_scope"] = "retained_witnesses";
        report["race_count_complete"] = false;
        report["memory_analysis"]["continue_after_race"] = true;
        report["memory_analysis"]["search_scope"] = "ordering_constraints";
        report["memory_analysis"]["violated_order_constraints"] = result.memory->violated_order_constraints;
      }
    }
    if((shared_value_orders || tensor_map_orders) && result.status()==VerificationStatus::kRaceFree &&
        result.memory && result.memory->search_complete) {
      std::unordered_map<std::uint32_t,std::size_t> same_value_groups;
      for(std::size_t group=0;group<result.memory->same_value_write_groups.size();++group)
        for(const auto id:result.memory->same_value_write_groups[group])
          same_value_groups.emplace(id.value(),group);
      for(const auto& [values,count,field,code]:{
          std::tuple{&kSharedConstants,shared_value_orders,"frontend_value_validation","shared_constant_interference_unproven"},
          std::tuple{&kRuntimeTensorMaps,tensor_map_orders,"tensor_map_validation","tensor_map_interference_unproven"}}) {
        if(!count)continue;
        const auto before = static_hb->stats();
        const auto error = ValidateReadFromWrites(input,*result.synchronization.certificate(),lifecycle_origins,
                                                  static_hb->get(),*values,same_value_groups);
        record_hb(values==&kSharedConstants?"shared_constant_interference":"tensor_map_interference", before);
        if(error) {
          report["status"]="shared_memory_value_unproven";
          report["reason"]=code;
          report["error"]={{"code",code},{"message",*error}};
          report[field]["status"]="unproven";
          return render();
        }
        report[field]["status"]="validated";
      }
      lifecycle_origins=OriginMap{};
    }
    // Same-value write obligations decide race freedom (docs/assumptions.md, "Same-value
    // writes"). Proven: one warning per sampled site pair. Otherwise the pair is a data race
    // (PTX ISA 8.7.1): the write that the value stage could not prove equal, paired with the
    // write that the race search accepted with it (unordered, on the same bytes); or,
    // undecided, the first obligation found.
    const bool same_value_pending = result.status() == VerificationStatus::kRaceFree &&
        result.memory && result.memory->search_complete && !result.memory->same_value_write_groups.empty();
    const auto settle_same_value = [&](const std::optional<SameValueFailure>& failure) {
      const auto& memory = *result.memory;
      auto& section = report["same_value_writes"];
      if (!failure) {
        section["status"] = "proven";
        section["warnings"] = memory.same_value_write_count;
        for (const auto& sample : memory.same_value_write_samples) {
          Json finding = finding_json(sample);
          finding["code"] = "same-value-writes";
          finding["message"] = "Unordered plain writes cover the same bytes; the value analysis proved "
              "that they store equal values, so they do not race (docs/assumptions.md, Same-value writes).";
          report["warnings"].push_back(std::move(finding));
        }
        report["warning_count"] = memory.warning_count + memory.same_value_write_count;
        report["warning_samples_truncated"] = memory.warning_count + memory.same_value_write_count >
            memory.duplicate_tma_store_warnings.size() + memory.same_value_write_samples.size();
        return;
      }
      section["status"] = failure->write ? "unproven" : "undecided";
      auto race = memory.same_value_write_samples.front();
      if (failure->write) {
        // The partner of the write in the race search's accepted pairs: unordered with it, on the
        // same bytes. O(log writes).
        const auto& partners = memory.same_value_write_partners;
        const auto found = std::lower_bound(partners.begin(), partners.end(), *failure->write,
            [](const auto& entry, AccessId id) { return entry.first < id; });
        if (found == partners.end() || found->first != *failure->write)
          throw std::logic_error("an unproven same-value write has no pair in the race search");
        const auto write = (*compute_accesses)[failure->write->value()];
        const auto partner = (*compute_accesses)[found->second.value()];
        auto overlap = model->mayOverlap(partner, write);
        race = {partner, write, overlap.status == OverlapStatus::kOverlap && overlap.evidence
                                    ? std::move(*overlap.evidence)
                                    : OverlapEvidence{"unordered writes of the same bytes (an accepted same-value "
                                                      "write pair)", std::nullopt}};
      }
      report["status"] = "potential_race";
      report["races"] = Json::array({finding_json(race)});
      report["race_count"] = 1;
      report["race_samples_truncated"] = false;
      report["diagnostics"] = Json::array({{{"code", failure->code}, {"stage", "memory_check"},
          {"message", failure->message}, {"details", {{"witnesses_path", "races"}, {"count", 1}}}}});
    };
    if (on_verified && result.status() == VerificationStatus::kRaceFree &&
        result.memory && result.memory->search_complete) {
      // The value stage reads the certificate, the accesses and the address model, never the static
      // HB queries (their relation index and caches): release them, and the freed pages, first.
      static_hb.reset();
      ReturnFreedPages("value.return_freed_pages");
      auto rendered = render();
      report_rendered = true;
      const auto failure = on_verified(input, *result.synchronization.certificate(), *result.memory,
                                       *compute_accesses, rendered);
      if (!same_value_pending) return rendered;
      settle_same_value(failure);
      return render();
    }
    if (same_value_pending)
      settle_same_value(SameValueFailure{"same_value_writes_unchecked",
          "Unordered writes cover the same bytes and are not races only if they store equal values; "
          "the value analysis that proves this was not requested.", std::nullopt});
  } catch (const SourceIrError& error) {
    report["status"] = "invalid_event_view";
    report["stage"] = "event_view_validation";
    report["reason"] = "invalid_event_view_structure";
    report["message"] = error.what();
  } catch (const Json::exception& error) {
    report["status"] = decoding_source_ir ? "invalid_event_view" : "internal_error";
    report["message"] = error.what();
  } catch (const std::invalid_argument& error) {
    report["status"] = decoding_source_ir ? "invalid_event_view" : "internal_error";
    report["message"] = error.what();
  } catch (const std::bad_alloc& error) {
    report["status"] = "allocation_failed";
    report["resource"] = {{"kind","memory"},{"origin","allocator"},{"cause","unknown"}};
    report["message"] = error.what();
  } catch (const std::exception& error) {
    report["status"] = "internal_error";
    report["message"] = error.what();
  }
  // RenderReport normalizes warning counts; do not apply it twice if the
  // numerical observer throws after receiving the completed verification.
  return report_rendered ? report.dump() : render();
}
}  // namespace

std::string AnalyzeSourceArtifact(SourceArtifact input, bool verify, const MemoryRaceOptions& memory,
                                  const PtxAssumptions& assumptions, ReachabilityOptions reachability,
                                  std::optional<double> wellsync_timeout_seconds,
                                  const VerifiedProgramObserver& on_verified,
                                  const MemoryInputProvider& memory_input,
                                  std::string_view established_verdict) {
  return Analyze(std::move(input), verify, memory, assumptions, reachability, wellsync_timeout_seconds, on_verified,
                 memory_input, established_verdict);
}

std::string AnalyzeSourceArtifact(std::string_view text, bool verify, const MemoryRaceOptions& memory,
                                  const PtxAssumptions& assumptions, ReachabilityOptions reachability,
                                  std::optional<double> wellsync_timeout_seconds,
                                  const VerifiedProgramObserver& on_verified) {
  return Analyze(text, verify, memory, assumptions, reachability, wellsync_timeout_seconds, on_verified);
}

std::string AnalyzeSourceArtifact(std::istream& input, bool verify, const MemoryRaceOptions& memory,
                                  const PtxAssumptions& assumptions, ReachabilityOptions reachability,
                                  std::optional<double> wellsync_timeout_seconds,
                                  const VerifiedProgramObserver& on_verified) {
  return Analyze(input, verify, memory, assumptions, reachability, wellsync_timeout_seconds, on_verified);
}
}  // namespace sentryward::pipeline
