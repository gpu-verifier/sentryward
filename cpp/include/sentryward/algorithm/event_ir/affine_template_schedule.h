#pragma once
#include <deque>
#include <map>
#include <set>
#include "sentryward/algorithm/base/affine_index.h"
#include "sentryward/algorithm/event_ir/event_families.h"

namespace sentryward::algorithm {

// One dependency column: `count` edges, the i-th from `from + from_step * i` to `to + to_step * i`
// (both steps 0 when count is 1). 32 bytes; the scheduler reads each column once.
struct ScheduleEdge {std::uint32_t from,to;std::uint64_t count;std::int64_t from_step,to_step;};

// Kahn scheduling over exact progression domains: a relation to every
// second or fourth member remains one relation, not a set of intervals.
// Work is proportional to stored relations and their intersections with ready
// domains. Domain refinements cost O(number of resulting residue patterns),
// not O(number of represented events). No reachability queries are needed.
// Memory per relation is one 48-byte record plus a 4-byte outgoing index; per family, one
// record and its runs (no per-family relation list).
class AffineTemplateSchedule final {
 public:
  struct Batch {std::size_t family;AffineDomain members;EventId first;std::uint64_t stride,count;};
 private:
  // Both domains are stored ascending. reversed retains the zipped mapping
  // from the first source member to the last target member (not all-to-all).
  // Families and member indices are below 2^32 (event identities are 32-bit); steps keep 64 bits.
  struct Relation {
    std::uint32_t source,target,from_first,from_count,to_first,to_count;
    std::uint64_t from_step,to_step;bool reversed=false;
    AffineDomain from() const{return {from_first,from_step,from_count};}
    AffineDomain to() const{return {to_first,to_step,to_count};}
  };
  struct Run {AffineDomain domain;std::size_t pending=0;bool done=false;};
  using ReadyKey=std::tuple<bool,std::uint64_t,std::uint64_t,std::size_t>;
  struct Family {std::vector<Run> runs;bool urgent=false;std::optional<ReadyKey> ready;std::size_t remaining=0;};
  using Queue=std::set<ReadyKey>;
  std::shared_ptr<const EventFamilies> layout_;
  std::vector<Family> families_;
  std::deque<Relation> relations_;
  // Outgoing relations of family f: outgoing_[outgoing_begin_[f] .. outgoing_begin_[f+1]), ascending.
  std::vector<std::size_t> outgoing_begin_;
  std::vector<std::uint32_t> outgoing_;
  Queue normal_,urgent_;
  std::size_t executed_=0,refinements_=0;
  static std::uint32_t narrow(std::uint64_t value) {
    if(value>UINT32_MAX)throw std::length_error("schedule domain exceeds 32-bit members");
    return static_cast<std::uint32_t>(value);
  }
  template<class Update> void change(std::size_t family,AffineDomain domain,Update update) {
    auto& runs=families_[family].runs;
    std::vector<Run> next;next.reserve(runs.size()+2);
    for(const auto& run:runs) {
      auto m=IntersectAffine(run.domain,domain);
      if(!m.count){next.push_back(run);continue;}
      for(auto remainder:SubtractAffine(run.domain,domain))next.push_back({remainder,run.pending,run.done});
      Run changed{{run.domain.first+run.domain.step*m.left,
          m.count>1?run.domain.step*m.left_step:1,m.count},run.pending,run.done};
      update(changed);next.push_back(changed);
    }
    if(next.size()>runs.size())refinements_+=next.size()-runs.size();
    // Equal readiness is bookkeeping, not a new semantic thread family. In
    // particular, after fan-in updates restore a uniform state, retain one
    // run instead of leaving singleton boundaries from old pending counts.
    if(!next.empty() && std::all_of(next.begin(),next.end(),[&](const Run& run) {
        return run.pending==next.front().pending && run.done==next.front().done;
      })) {
      next.front().domain={0,1,layout_->families()[family].count};next.resize(1);
    }
    // Copy into the family's own buffer: its capacity stays the largest run count it has held,
    // not the scratch reserve above (most families keep one run).
    runs.assign(next.begin(),next.end());
  }
  void refresh(std::size_t family) {
    auto& f=families_[family];auto& queue=f.urgent?urgent_:normal_;
    if(f.ready)queue.erase(*f.ready);f.ready.reset();
    const auto& shape=layout_->families()[family];
    for(const auto& run:f.runs)if(!run.pending && !run.done) {
      auto first=shape.first.value()+shape.stride*run.domain.first;
      // Scheduling priority is not an added dependency. Prefer an entire
      // ready family, then a large ready domain, before consuming a partial
      // prefix that another ready producer could make whole.
      const ReadyKey candidate{run.domain.count!=f.remaining,UINT64_MAX-run.domain.count,first,family};
      if(!f.ready || candidate<*f.ready)f.ready=candidate;
    }
    if(f.ready)queue.insert(*f.ready);
  }
 public:
  // `layout`: the event families. `stored`: the events with the lowest identities; a family whose
  // first event is stored is urgent when that event is urgent-derived, any later family is normal.
  // `edges`: the dependency columns, in order.
  AffineTemplateSchedule(std::shared_ptr<const EventFamilies> layout,const EventRecords& stored,
      const std::vector<ScheduleEdge>& edges)
      :layout_(std::move(layout)) {
    families_.reserve(layout_->families().size());
    for(std::size_t i=0;i<layout_->families().size();++i) {
      const auto& f=layout_->families()[i];
      const bool urgent=f.first.value()<stored.size() &&
          stored.at(f.first.value()).scheduling_class==EventSchedulingClass::kUrgentDerived;
      families_.push_back({{{{0,1,f.count},0,false}},urgent,{},f.count});
    }
    for(const auto& edge:edges) {
      const auto count=static_cast<std::size_t>(edge.count);
      if(!count)continue;
      const auto endpoint=[](__int128 value) {
        if(value<0 || value>UINT32_MAX)throw std::invalid_argument("schedule endpoint progression overflows");
        return std::uint64_t(value);
      };
      auto source_first=std::uint64_t(edge.from),target_first=std::uint64_t(edge.to);
      auto source_step=edge.from_step,target_step=edge.to_step;
      if(source_step<0) {
        source_first=endpoint(__int128(source_first)+__int128(source_step)*(count-1));
        target_first=endpoint(__int128(target_first)+__int128(target_step)*(count-1));
        if(source_step==INT64_MIN || target_step==INT64_MIN)throw std::invalid_argument("schedule stride overflows");
        source_step=-source_step;target_step=-target_step;
      }
      std::size_t covered=0;
      layout_->intersect({source_first,std::uint64_t(source_step),count},[&](auto sf,auto sm) {
        if(!source_step){sm.count=count;sm.left_step=1;sm.right_step=0;}
        const auto target_start=endpoint(__int128(target_first)+__int128(target_step)*sm.left);
        const __int128 signed_step=__int128(target_step)*sm.left_step;
        const bool reversed=signed_step<0;
        const auto target_end=endpoint(__int128(target_start)+signed_step*(sm.count-1));
        const AffineDomain target{reversed?target_end:target_start,
            std::uint64_t(reversed?-signed_step:signed_step),sm.count};
        layout_->intersect(target,[&](auto tf,auto tm) {
          if(!target.step){tm.count=sm.count;tm.left_step=1;tm.right_step=0;}
          const auto first_source_index=reversed?sm.count-1-(tm.left+tm.left_step*(tm.count-1)):tm.left;
          const Relation relation{narrow(sf),narrow(tf),narrow(sm.right+sm.right_step*first_source_index),
              narrow(tm.count),narrow(tm.right),narrow(tm.count),sm.right_step*tm.left_step,tm.right_step,reversed};
          relations_.push_back(relation);
          const auto to=relation.to();
          change(tf,to,[&](Run& run){run.pending+=to.step?1:to.count;});
          covered+=tm.count;
        });
      });
      if(covered!=count)throw std::logic_error("missing schedule edge endpoint");
    }
    // Outgoing lists in relation order (a counting sort by source family).
    if(relations_.size()>UINT32_MAX)throw std::length_error("schedule relations exceed 32-bit indices");
    outgoing_begin_.assign(families_.size()+1,0);
    for(const auto& r:relations_)++outgoing_begin_[r.source+1];
    for(std::size_t i=0;i<families_.size();++i)outgoing_begin_[i+1]+=outgoing_begin_[i];
    outgoing_.resize(relations_.size());
    {
      auto cursor=outgoing_begin_;
      for(std::size_t id=0;id<relations_.size();++id)outgoing_[cursor[relations_[id].source]++]=std::uint32_t(id);
    }
    for(std::size_t i=0;i<families_.size();++i)refresh(i);
  }
  std::size_t familyCount() const{return families_.size();}
  std::size_t relationCount() const{return relations_.size();}
  std::size_t executedCount() const{return executed_;}
  std::size_t domainRefinements() const{return refinements_;}
  const std::shared_ptr<const EventFamilies>& layout() const{return layout_;}
  std::optional<Batch> next(bool urgent) const {
    const auto& queue=urgent?urgent_:normal_;if(queue.empty())return {};
    const auto [partial,inverse_count,id,family]=*queue.begin();const auto& f=layout_->families()[family];
    (void)partial;(void)inverse_count;
    for(const auto& run:families_[family].runs)
      if(!run.pending && !run.done && f.first.value()+f.stride*run.domain.first==id)
        return Batch{family,run.domain,EventId(id),f.stride*run.domain.step,run.domain.count};
    throw std::logic_error("missing ready domain");
  }
  void finish(const Batch& batch) {
    change(batch.family,batch.members,[](Run& run) {
      if(run.pending || run.done)throw std::logic_error("event domain not ready");run.done=true;
    });
    executed_+=batch.count;families_[batch.family].remaining-=batch.count;refresh(batch.family);
    for(auto k=outgoing_begin_[batch.family];k<outgoing_begin_[batch.family+1];++k) {
      const auto& r=relations_[outgoing_[k]];const auto from=r.from(),to=r.to();
      auto m=IntersectAffine(from,batch.members);if(!m.count)continue;
      if(!from.step){m.count=from.count;m.left_step=1;}
      const auto first_target_index=r.reversed?from.count-1-(m.left+m.left_step*(m.count-1)):m.left;
      const AffineDomain target{to.first+to.step*first_target_index,to.step*m.left_step,m.count};
      change(r.target,target,[&](Run& run) {
        const auto decrement=target.step?1:target.count;
        if(run.pending<decrement)throw std::logic_error("domain dependency underflow");run.pending-=decrement;
      });refresh(r.target);
    }
  }
};
} // namespace sentryward::algorithm
