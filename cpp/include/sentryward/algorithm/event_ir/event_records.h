#pragma once
#include "sentryward/algorithm/base/template_records.h"
#include "sentryward/algorithm/base/record_delta.h"
#include "sentryward/algorithm/event_ir/event.h"
#include <array>
#include <algorithm>
#include <vector>
namespace sentryward::algorithm {
struct EventRecordCodec {
  struct Binding {
    EventId id; InstId origin; ActorId actor; AddressId address;
    AsyncOpId async_id{}; AddressId destination{};
    SharedArray<std::uint32_t> extra_endpoints{};
    // The payload's fresh identity: a collective's SyncId, a waited state or a produced state.
    std::uint32_t token = 0;
    friend bool operator==(const Binding&,const Binding&)=default;
  };
  struct Delta {
    std::array<std::int64_t, 7> fields{};
    std::vector<std::int64_t> extra_endpoints;
    Delta() = default;
    Delta(std::initializer_list<std::int64_t> values) {
      if (values.size() != fields.size()) throw std::invalid_argument("event binding delta width");
      std::copy(values.begin(), values.end(), fields.begin());
    }
    std::int64_t operator[](std::size_t i) const { return fields[i]; }
    friend bool operator==(const Delta&, const Delta&) = default;
  };
  // Members (threads) of one column share their token, as when it was part of the prototype;
  // it advances only across ordered iterations.
  static bool memberStep(const Delta& delta) { return delta[6]==0; }
  static std::optional<Delta> difference(const Binding& a,const Binding& b) {
    Delta delta{std::int64_t(b.id.value())-a.id.value(),
      std::int64_t(b.origin.value())-a.origin.value(),
      std::int64_t(b.actor.value())-a.actor.value(),
      std::int64_t(b.address.value())-a.address.value(),
      std::int64_t(b.async_id.value())-a.async_id.value(),
      std::int64_t(b.destination.value())-a.destination.value(),
      std::int64_t(b.token)-a.token};
    if (a.extra_endpoints.size() != b.extra_endpoints.size()) return {};
    for (std::size_t i = 0; i < a.extra_endpoints.size(); ++i)
      delta.extra_endpoints.push_back(std::int64_t(b.extra_endpoints[i]) - a.extra_endpoints[i]);
    return delta;
  }
  static std::optional<Binding> translate(const Binding& base,const Delta& delta,std::size_t index) {
    std::array<std::uint32_t,7> fields{base.id.value(),base.origin.value(),
                                     base.actor.value(),base.address.value(),
                                     base.async_id.value(),base.destination.value(),base.token};
    for(std::size_t i=0;i<fields.size();++i) {
      const auto value=TranslateField(fields[i],delta[i],index);
      if(!value)return {};
      fields[i]=*value;
    }
    auto extra = TranslateArray(base.extra_endpoints, delta.extra_endpoints, index);
    if (!extra) return {};
    return Binding{EventId(fields[0]),InstId(fields[1]),ActorId(fields[2]),AddressId(fields[3]),
        AsyncOpId(fields[4]),AddressId(fields[5]), std::move(*extra), fields[6]};
  }
  // base + i*a + j*b, field by field, with the extra endpoints rewritten once; nullopt when a final
  // field is out of range. It agrees with translate(translate(base, a, i), b, j) whenever that
  // succeeds, and also accepts an out-of-range intermediate translate(base, a, i).
  static std::optional<Binding> translate(const Binding& base,const Delta& a,std::size_t i,const Delta& b,std::size_t j) {
    std::array<std::uint32_t,7> fields{base.id.value(),base.origin.value(),base.actor.value(),base.address.value(),
                                     base.async_id.value(),base.destination.value(),base.token};
    for(std::size_t k=0;k<fields.size();++k) {
      const auto value=TranslateField(fields[k],a[k],i,b[k],j);
      if(!value)return {};
      fields[k]=*value;
    }
    auto extra=TranslateArray(base.extra_endpoints,a.extra_endpoints,i,b.extra_endpoints,j);
    if(!extra)return {};
    return Binding{EventId(fields[0]),InstId(fields[1]),ActorId(fields[2]),AddressId(fields[3]),
        AsyncOpId(fields[4]),AddressId(fields[5]),std::move(*extra),fields[6]};
  }
  static bool split(Event& event,Binding& binding){
    auto* issue=std::get_if<ImmediateMemoryIssueEvent>(&event.payload);
    auto* exec=std::get_if<ImmediateMemoryExecEvent>(&event.payload);
    binding={event.id,event.origin.value_or(InstId{}),event.actor.value_or(ActorId{}),issue?issue->address:exec?exec->address:AddressId{}};
    std::visit([&](auto& payload) {
      if constexpr(requires { payload.async_id; }) {
        binding.async_id=payload.async_id;payload.async_id=AsyncOpId{};
      }
      if constexpr(requires { payload.source; payload.destination; }) {
        binding.address=payload.source;binding.destination=payload.destination;
        payload.source=AddressId{};payload.destination=AddressId{};
      }
      if constexpr(requires { payload.sync_id.value(); }) { binding.token=payload.sync_id.value();payload.sync_id=SyncId{}; }
      if constexpr(requires { payload.state.value(); }) { binding.token=payload.state.value();payload.state=StateId{}; }
      if constexpr(requires { payload.produced_state->value(); })
        if(payload.produced_state) { binding.token=payload.produced_state->value();payload.produced_state=StateId{}; }
    },event.payload);
    event.id=EventId{};
    if (auto* effect = std::get_if<GenericAsyncEffectEvent>(&event.payload)) {
      std::vector<std::uint32_t> extra;
      effect->accesses = effect->accesses.transformed([&](std::size_t i, MemoryEffect access) {
        std::uint32_t endpoint;
        if (auto* address = std::get_if<AddressId>(&access.endpoint)) {
          endpoint = address->value();
          *address = AddressId{};
        } else {
          auto& reg = std::get<RegisterAddress>(access.endpoint);
          endpoint = reg.actor.value();
          reg.actor = ActorId{};
        }
        if (i < 2) (i == 0 ? binding.address : binding.destination) = AddressId(endpoint);
        else extra.push_back(endpoint);
        return access;
      });
      binding.extra_endpoints = std::move(extra);
    }
    if(event.origin)event.origin=InstId{};
    if(event.actor)event.actor=ActorId{};
    if(issue)issue->address=AddressId{};else if(exec)exec->address=AddressId{};
    return true;
  }
  static void bind(Event& event,const Binding& binding){
    event.id=binding.id;
    if(event.origin)event.origin=binding.origin;
    if(event.actor)event.actor=binding.actor;
    std::visit([&](auto& payload) {
      if constexpr(requires { payload.async_id; })payload.async_id=binding.async_id;
      if constexpr(requires { payload.source; payload.destination; }) {
        payload.source=binding.address;payload.destination=binding.destination;
      }
      if constexpr(requires { payload.sync_id.value(); }) payload.sync_id=SyncId(binding.token);
      if constexpr(requires { payload.state.value(); }) payload.state=StateId(binding.token);
      if constexpr(requires { payload.produced_state->value(); })
        if(payload.produced_state) payload.produced_state=StateId(binding.token);
    },event.payload);
    if(auto* issue=std::get_if<ImmediateMemoryIssueEvent>(&event.payload))issue->address=binding.address;
    else if(auto* exec=std::get_if<ImmediateMemoryExecEvent>(&event.payload))exec->address=binding.address;
    else if (auto* effect = std::get_if<GenericAsyncEffectEvent>(&event.payload)) {
      effect->accesses = effect->accesses.transformed([&](std::size_t i, MemoryEffect access) {
        const auto endpoint = i < 2 ? (i == 0 ? binding.address : binding.destination).value()
                                    : binding.extra_endpoints.at(i - 2);
        if (auto* address = std::get_if<AddressId>(&access.endpoint)) {
          *address = AddressId(endpoint);
        } else std::get<RegisterAddress>(access.endpoint).actor = ActorId(endpoint);
        return access;
      });
    }
  }
  static std::size_t hash(const Event& event){
    auto h=event.payload.index();HashCombine(h,static_cast<unsigned>(event.scheduling_class));
    HashCombine(h,event.origin.has_value());HashCombine(h,event.actor.has_value());
    std::visit([&](const auto& payload) {
      if constexpr(requires { payload.effect_index; })HashCombine(h,payload.effect_index);
      if constexpr(requires { payload.detached_accesses; })HashCombine(h,payload.detached_accesses);
      if constexpr(requires { payload.checks_issue_initialization; })HashCombine(h,payload.checks_issue_initialization);
      if constexpr(requires { payload.detached_access_count; })HashCombine(h,payload.detached_access_count);
      if constexpr(requires { payload.detached_transfer; })HashCombine(h,payload.detached_transfer);
      if constexpr(requires { payload.barriers; })
        for(auto barrier:payload.barriers)HashCombine(h,barrier.value());
      if constexpr(requires { payload.accesses; })for(const auto& access:payload.accesses) {
        HashCombine(h,static_cast<unsigned>(access.mode));
        HashCombine(h,access.endpoint.index());
        std::visit([&](const auto& endpoint) {
          if constexpr(requires { endpoint.actor; }) {
            HashCombine(h,endpoint.actor.value());HashCombine(h,std::hash<std::string>{}(endpoint.name));
          } else HashCombine(h,endpoint.value());
        },access.endpoint);
        HashCombine(h,access.bytes.has_value());
        if(access.bytes)HashCombine(h,*access.bytes);
        HashCombine(h,access.atomic_scope.has_value());
        if(access.atomic_scope)HashCombine(h,static_cast<unsigned>(*access.atomic_scope));
      }
      if constexpr(requires { payload.completion; }) {
        HashCombine(h,payload.completion.has_value());
        if(payload.completion) {
          const auto effect=[&](const auto& action) {
            HashCombine(h,action.barrier.value());
            if constexpr(requires { action.bytes; })HashCombine(h,action.bytes);
            else HashCombine(h,action.arrivals);
          };
          if constexpr(requires { payload.completion->index(); }) {
            HashCombine(h,payload.completion->index());std::visit(effect,*payload.completion);
          } else effect(*payload.completion);
        }
      }
      if constexpr(requires { payload.direction; })HashCombine(h,static_cast<unsigned>(payload.direction));
      if constexpr(requires { payload.bytes; })HashCombine(h,payload.bytes);
      if constexpr(requires { payload.barrier; })HashCombine(h,payload.barrier.value());
      if constexpr(requires { payload.state; })HashCombine(h,payload.state.value());
      if constexpr(requires { payload.sync_id; })HashCombine(h,payload.sync_id.value());
      if constexpr(requires { payload.kind; })HashCombine(h,static_cast<unsigned>(payload.kind));
      if constexpr(requires { payload.expected_arrivals; })HashCombine(h,payload.expected_arrivals);
      if constexpr(requires { payload.arrival_decrement; })HashCombine(h,payload.arrival_decrement);
      if constexpr(requires { payload.transaction_increment; })HashCombine(h,payload.transaction_increment);
      if constexpr(requires { payload.arrivals; })HashCombine(h,payload.arrivals);
      if constexpr(requires { payload.phase; })HashCombine(h,payload.phase);
      if constexpr(requires { payload.parity; })HashCombine(h,payload.parity);
      if constexpr(requires { payload.blocking; })HashCombine(h,payload.blocking);
      if constexpr(requires { payload.produced_state; }) {
        HashCombine(h,payload.produced_state.has_value());
        if(payload.produced_state)HashCombine(h,payload.produced_state->value());
      }
    },event.payload);
    return h;
  }
};
using EventRecords=TemplateRecords<Event,EventRecordCodec>;
// Whether fewer than half of the events are unrolled bindings, so the template-aware algorithms
// (TemplateTopologicalOrder, family reachability) are preferred over per-event ones.
inline bool MostlyTemplateCompressed(const EventRecords& events) {
  return events.unrolledBindingCount()*2<events.size();
}
// Whether event `index` is urgent-derived (Event::isUrgentDerived), read from its stored record's
// scheduling class, which EventRecordCodec::bind never changes: no record is rebuilt.
// O(log segments).
inline bool IsUrgentDerived(const EventRecords& events,std::size_t index) {
  return events.header(index,[](const Event& prototype,const EventRecordCodec::Binding*,
      const EventRecordCodec::Delta*,std::size_t,const EventRecordCodec::Delta*,std::size_t) {
    return prototype.scheduling_class;
  })==EventSchedulingClass::kUrgentDerived;
}
} // namespace sentryward::algorithm
