#include "sentryward/algorithm/analysis/family_hb_reachability.h"
#include "sentryward/algorithm/analysis/alternate_topological_order.h"
#include "sentryward/algorithm/analysis/chain_frontier.h"
#include <array>
#include <bit>
#include <deque>
#include <unordered_map>

namespace sentryward::algorithm {
namespace {
std::shared_ptr<EventRelations> BuildTopology(const HappensBeforeGraph& graph) {
  ProfileScope profile("oracle.family.build_topology");
  // Only the small certified delta is copied; immutable base relations stay shared.
  return std::make_shared<EventRelations>(*graph.relationStorage());
}
class FamilyIndex final : public FamilyHbReachability {
 public:
  FamilyIndex(const HappensBeforeGraph& graph,HbReachabilityOptions options,bool reverse)
      : graph_(graph),version_(graph.version()),options_(options),reverse_(reverse),
        topology_owner_(BuildTopology(graph)),topology_(*topology_owner_),chains_(graph,topology_) {
    ProfileScope profile("oracle.family.alternate_order");
    alternate_.emplace(graph.events(),std::shared_ptr<const EventRelations>(topology_owner_));
    alternate_edge_count_=graph.edgeCount();profile.nodes=alternate_->runCount();
  }
  const HappensBeforeGraph& graph() const noexcept override { return graph_; }
  std::string_view name() const noexcept override { return "event-family-relations"; }
  HbReachabilityStats stats() const noexcept override { return stats_; }
  void refreshAppendOnly() override {
    if(graph_.version()==version_)return;
    ProfileScope profile("oracle.family.append");
    if(alternate_ && alternate_->size()!=graph_.eventCount())alternate_.reset();
    if(alternate_)for(std::size_t i=alternate_edge_count_;i<graph_.edgeCount();++i) {
      const auto edge=graph_.edges()[i];
      if(alternate_->rank(edge.from)>=alternate_->rank(edge.to)) { alternate_.reset();break; }
    }
    alternate_edge_count_=graph_.edgeCount();
    topology_.append(graph_.eventCount(),graph_.edges());chains_.append();version_=graph_.version();
  }
  bool reaches(EventId from,EventId to) override {
    unchanged();validate(from);validate(to);++stats_.queries;
    if(auto answer=known(from,to))return *answer;
    const ChainQueryIndex::Request request{to,1,true};
    const auto answer=query(std::span(&from,1),std::span(&request,1))[0]!=0;
    remember(from,to,answer);return answer;
  }
  std::vector<std::uint8_t> reachesBatch(std::span<const HbQuery> queries) override {
    unchanged();++stats_.batches;stats_.queries+=queries.size();
    std::vector<std::uint8_t> answers(queries.size());
    std::vector<std::size_t> pending;
    std::unordered_map<std::uint32_t,std::size_t> sources,targets;
    for(std::size_t i=0;i<queries.size();++i) {
      const auto& q=queries[i];validate(q.from);validate(q.to);
      if(auto answer=known(q.from,q.to)) { answers[i]=*answer;continue; }
      pending.push_back(i);
      ++sources[q.from.value()];++targets[q.to.value()];
    }
    if(pending.empty())return answers;
    const bool prefer_transpose=targets.size()<sources.size();
    std::array<std::vector<std::size_t>,2> directions;
    for(auto index:pending) {
      const auto& q=queries[index];
      const auto from_uses=sources.at(q.from.value()),to_uses=targets.at(q.to.value());
      const bool transpose=to_uses==from_uses?prefer_transpose:to_uses>from_uses;
      directions[transpose].push_back(index);
    }
    const auto propagate=[&](bool transpose) {
      auto& pending_direction=directions[transpose];
      if(pending_direction.empty())return;
      std::unordered_map<std::uint32_t,std::size_t> ranks;
      const auto seed_of=[&](std::size_t index) { return transpose?queries[index].to:queries[index].from; };
      for(auto index:pending_direction)ranks.try_emplace(seed_of(index).value(),0);
      // Rank each distinct seed once; sorting must not decode ranks per comparison.
      for(auto& [id,rank]:ranks) {
        const EventId seed(id);
        rank=alternate_?alternate_->rank(seed):
            graph_.traceOrder()?graph_.traceOrder()->rank(seed):id;
      }
      std::sort(pending_direction.begin(),pending_direction.end(),[&](auto a,auto b) {
        const auto x=seed_of(a),y=seed_of(b);
        return std::tuple(ranks.at(x.value()),x,a)<std::tuple(ranks.at(y.value()),y,b);
      });
      const auto limit=std::min(std::size_t(64),options_.max_batch_sources);
      for(std::size_t begin=0;begin<pending_direction.size();) {
        auto end=begin;
        std::vector<EventId> seeds;
        std::vector<ChainQueryIndex::Request> requests;
        seeds.reserve(limit);
        while(end<pending_direction.size() && seeds.size()<limit) {
          const auto seed=seed_of(pending_direction[end]);
          const auto label=std::uint64_t(1)<<seeds.size();
          seeds.push_back(seed);
          do {
            const auto& q=queries[pending_direction[end++]];
            requests.push_back({transpose?q.from:q.to,label,true});
          } while(end<pending_direction.size() && seed_of(pending_direction[end])==seed);
        }
        ProfileScope batch_profile("oracle.family.pair_batch");
        batch_profile.nodes=seeds.size();batch_profile.edges=requests.size();
        const auto result=query(seeds,requests,transpose);
        for(std::size_t i=0;i<result.size();++i) {
          const auto index=pending_direction[begin+i];answers[index]=bool(result[i]);remember(queries[index].from,queries[index].to,answers[index]);
        }
        begin=end;
      }
    };
    propagate(false);propagate(true);
    return answers;
  }
  std::vector<std::uint8_t> allReachMany(std::span<const EventId> sources,std::span<const EventId> targets) override {
    unchanged();++stats_.batches;
    return allReach<false>(sources,targets,stats_.edge_visits);
  }
  std::vector<std::optional<EventId>> findAncestors(std::span<const EventId> sources,std::span<const EventId> targets) override {
    unchanged();++stats_.batches;
    return ancestors<false>(sources,targets,stats_.edge_visits);
  }
  // Every family's trace-order rank bounds (the chain filter's), so that queries only read them.
  // O(families).
  void prepareConcurrentQueries() override {
    unchanged();
    if(const auto* order=graph_.traceOrder()) {
      const auto& families=topology_.layout()->families();
      if(rank_bounds_.size()<families.size())rank_bounds_.resize(families.size(),{SIZE_MAX,0});
      for(std::size_t f=0;f<families.size();++f)
        if(rank_bounds_[f].first==SIZE_MAX)rank_bounds_[f]=order->rankBounds(families[f].first,families[f].stride,families[f].count);
    }
    // The departure cut's chain flags, so that concurrent queries only read them. O(families).
    for(bool backward:{false,true})for(std::size_t chain=0;chain<chains_.chainCount();++chain)monotoneChain<false>(chain,backward);
    prepared_version_=version_;
  }
  std::vector<std::uint8_t> allReachManyConcurrent(std::span<const EventId> sources,std::span<const EventId> targets,
      std::size_t& edge_visits) const override {
    concurrentReady();
    return const_cast<FamilyIndex*>(this)->allReach<true>(sources,targets,edge_visits);
  }
  std::vector<std::optional<EventId>> findAncestorsConcurrent(std::span<const EventId> sources,std::span<const EventId> targets,
      std::size_t& edge_visits) const override {
    concurrentReady();
    return const_cast<FamilyIndex*>(this)->ancestors<true>(sources,targets,edge_visits);
  }
  void recordConcurrentQueries(std::size_t calls,std::size_t edge_visits) override {
    stats_.batches+=calls;stats_.edge_visits+=edge_visits;
  }
 private:
  // allReachMany's and findAncestors's answers; Concurrent: without the pair cache and the
  // statistics, reading only the prepared rank bounds (shared state is then only read).
  template<bool Concurrent>
  std::vector<std::uint8_t> allReach(std::span<const EventId> sources,std::span<const EventId> targets,std::size_t& edge_visits) {
    std::vector<std::uint8_t> result(targets.size());
    for(auto source:sources)if(!graph_.contains(source))return result;
    for(std::size_t i=0;i<targets.size();++i)result[i]=graph_.contains(targets[i]);
    const auto seeds=unique(sources);
    // Transpose the complete relation when targets are the smaller side.
    // One bit per target; intersect source answers to implement universal
    // quantification, rather than materializing sources x targets queries.
    if(targets.size()>1 && targets.size()<seeds.size() &&
        std::all_of(result.begin(),result.end(),[](auto valid){return valid!=0;})) {
      ProfileScope profile("oracle.family.all_relation_transpose");
      for(std::size_t begin=0;begin<targets.size();begin+=64) {
        const auto count=std::min(std::size_t(64),targets.size()-begin);
        const auto full=count==64?UINT64_MAX:(std::uint64_t(1)<<count)-1;
        std::vector<ChainQueryIndex::Request> requests;
        requests.reserve(seeds.size());
        for(auto source:seeds)requests.push_back({source,full,true});
        const auto answers=queryWith<Concurrent>(targets.subspan(begin,count),requests,true,false,edge_visits);
        auto common=full;
        for(auto answer:answers)common&=answer;
        for(std::size_t i=0;i<count;++i)result[begin+i]=result[begin+i] && ((common>>i)&1);
        profile.nodes+=count;profile.edges+=requests.size();
      }
      return result;
    }
    if(targets.size()==1 && result[0]) {
      std::vector<ChainQueryIndex::Request> requests;
      for(auto source:seeds) {
        if(auto answer=Concurrent?filtered(source,targets[0]):known(source,targets[0])) { if(!*answer)result[0]=false; }
        else requests.push_back({source,1,true});
      }
      if(!result[0])return result;
      const auto answers=queryWith<Concurrent>(targets,requests,true,false,edge_visits);
      if constexpr(!Concurrent)
        for(std::size_t i=0;i<answers.size();++i)remember(requests[i].target,targets[0],answers[i]!=0);
      result[0]=std::all_of(answers.begin(),answers.end(),[](auto value){return value==1;});return result;
    }
    for(std::size_t begin=0;begin<seeds.size();begin+=64) {
      const auto count=std::min(std::size_t(64),seeds.size()-begin);
      const auto full=count==64?UINT64_MAX:(std::uint64_t(1)<<count)-1;
      std::vector<ChainQueryIndex::Request> requests;std::vector<std::size_t> indexes;
      for(std::size_t i=0;i<targets.size();++i)if(result[i]) { requests.push_back({targets[i],full,true});indexes.push_back(i); }
      const auto answers=queryWith<Concurrent>(std::span(seeds).subspan(begin,count),requests,false,false,edge_visits);
      for(std::size_t i=0;i<answers.size();++i)result[indexes[i]]=answers[i]==full;
    }
    return result;
  }
  template<bool Concurrent>
  std::vector<std::optional<EventId>> ancestors(std::span<const EventId> sources,std::span<const EventId> targets,std::size_t& edge_visits) {
    std::vector<std::optional<EventId>> result(targets.size());const auto seeds=unique(sources);
    if(targets.size()==1 && graph_.contains(targets[0])) {
      std::vector<ChainQueryIndex::Request> requests;
      for(auto source:seeds)requests.push_back({source,1,true});
      const auto answers=queryWith<Concurrent>(targets,requests,true,true,edge_visits);
      for(std::size_t i=0;i<answers.size();++i)if(answers[i]) { result[0]=seeds[i];break; }
      return result;
    }
    for(std::size_t begin=0;begin<seeds.size();begin+=64) {
      const auto count=std::min(std::size_t(64),seeds.size()-begin);
      const auto full=count==64?UINT64_MAX:(std::uint64_t(1)<<count)-1;
      std::vector<ChainQueryIndex::Request> requests;std::vector<std::size_t> indexes;
      for(std::size_t i=0;i<targets.size();++i)if(!result[i] && graph_.contains(targets[i])) { requests.push_back({targets[i],full,false});indexes.push_back(i); }
      const auto answers=queryWith<Concurrent>(std::span(seeds).subspan(begin,count),requests,false,false,edge_visits);
      for(std::size_t i=0;i<answers.size();++i)if(answers[i])result[indexes[i]]=seeds[begin+std::countr_zero(answers[i])];
    }
    return result;
  }
  void unchanged() const { if(graph_.version()!=version_)throw std::logic_error("graph changed during family HB query"); }
  void validate(EventId event) const { if(!graph_.contains(event))throw std::invalid_argument("HB query references an unknown event"); }
  std::vector<EventId> unique(std::span<const EventId> values) const {
    std::vector<EventId> result;for(auto value:values)if(graph_.contains(value))result.push_back(value);
    std::sort(result.begin(),result.end());result.erase(std::unique(result.begin(),result.end()),result.end());return result;
  }
  static std::uint64_t key(EventId from,EventId to) { return (std::uint64_t(from.value())<<32)|to.value(); }
  // The answers decided by the chains and the topological orders alone (no cache). Const.
  std::optional<bool> filtered(EventId from,EventId to) const {
    if(auto answer=chains_.sameChain(reverse_?to:from,reverse_?from:to))return answer;
    const auto a=reverse_?to:from,b=reverse_?from:to;
    if((graph_.traceOrder() && graph_.traceOrder()->rank(a)>=graph_.traceOrder()->rank(b)) ||
        (alternate_ && alternate_->rank(a)>=alternate_->rank(b)))return false;
    return {};
  }
  std::optional<bool> known(EventId from,EventId to) {
    if(auto answer=filtered(from,to)) { ++stats_.filtered_queries;return answer; }
    if(auto it=cache_.find(key(from,to));it!=cache_.end() && (it->second.answer || it->second.version==version_)) { ++stats_.cache_hits;return it->second.answer; }
    return {};
  }
  void concurrentReady() const {
    unchanged();
    if(prepared_version_!=version_)throw std::logic_error("concurrent family HB query without PrepareConcurrentQueries");
  }
  void remember(EventId from,EventId to,bool answer) {
    const auto limit=std::min(options_.cached_pairs,options_.index_budget_bytes/64);if(!limit)return;
    const auto id=key(from,to);
    if(auto it=cache_.find(id);it!=cache_.end()) { it->second={answer,version_};return; }
    while(cache_.size()>=limit) { cache_.erase(cache_fifo_.front());cache_fifo_.pop_front(); }
    cache_.emplace(id,CacheEntry{answer,version_});cache_fifo_.push_back(id);
    stats_.peak_index_bytes=std::max(stats_.peak_index_bytes,cache_.size()*64);
  }
  std::vector<std::uint64_t> query(std::span<const EventId> seeds,std::span<const ChainQueryIndex::Request> requests,
      bool transpose=false,bool stop_on_any=false) {
    return queryWith<false>(seeds,requests,transpose,stop_on_any,stats_.edge_visits);
  }
  // Concurrent: the rank bounds are prepared (PrepareConcurrentQueries), so this only reads them.
  template<bool Concurrent>
  std::vector<std::uint64_t> queryWith(std::span<const EventId> seeds,std::span<const ChainQueryIndex::Request> requests,
      bool transpose,bool stop_on_any,std::size_t& edge_visits) {
    if(requests.empty())return {};
    std::size_t lo1=SIZE_MAX,hi1=0,lo2=SIZE_MAX,hi2=0;
    const auto endpoint=[&](EventId event) {
      if(const auto* order=graph_.traceOrder()) { const auto r=order->rank(event);lo1=std::min(lo1,r);hi1=std::max(hi1,r); }
      if(alternate_) { const auto r=alternate_->rank(event);lo2=std::min(lo2,r);hi2=std::max(hi2,r); }
    };
    for(auto seed:seeds)endpoint(seed);for(const auto& request:requests)endpoint(request.target);
    if constexpr(!Concurrent)
      if(rank_bounds_.size()<topology_.layout()->families().size())rank_bounds_.resize(topology_.layout()->families().size(),{SIZE_MAX,0});
    const bool backward=transpose!=reverse_;
    // A walk only rises in both topological orders (falls when backward): members of a family
    // entirely past the endpoints' window in the walk's direction reach no request. Along a
    // chain whose bounds are monotone in that direction no later family can either. Used only
    // when every request asks for all its labels and the walk does not stop at a first answer:
    // those answers are the reached labels themselves, independent of the order of the walk.
    const bool order_free=!stop_on_any &&
        std::all_of(requests.begin(),requests.end(),[](const auto& request){return request.all;});
    ChainQueryIndex::Departure departure;
    if(order_free)departure=[&](std::size_t chain,std::size_t family) -> int {
      bool past=false;
      if(graph_.traceOrder()) {
        const auto bounds=rankBounds<Concurrent>(family);
        past=backward?bounds.second<lo1:bounds.first>hi1;
      }
      if(!past && alternate_) { const auto bounds=alternate_->familyBounds(family);past=backward?bounds.second<lo2:bounds.first>hi2; }
      if(!past)return 2;
      return monotoneChain<Concurrent>(chain,backward)?0:1;
    };
    return chains_.query(seeds,requests,[&](std::size_t family) {
      if(const auto* order=graph_.traceOrder()) {
        auto bounds=rank_bounds_[family];
        if constexpr(!Concurrent)
          if(bounds.first==SIZE_MAX) { const auto& group=topology_.layout()->families()[family];rank_bounds_[family]=bounds=order->rankBounds(group.first,group.stride,group.count); }
        if(bounds.second<lo1 || bounds.first>hi1)return false;
      }
      if(alternate_) { const auto bounds=alternate_->familyBounds(family);if(bounds.second<lo2 || bounds.first>hi2)return false; }
      return true;
    },edge_visits,transpose!=reverse_,stop_on_any,departure);
  }
  // A family's trace-rank bounds; Concurrent reads only the prepared ones.
  template<bool Concurrent>
  std::pair<std::size_t,std::size_t> rankBounds(std::size_t family) {
    auto bounds=rank_bounds_[family];
    if constexpr(!Concurrent)
      if(bounds.first==SIZE_MAX) {
        const auto& group=topology_.layout()->families()[family];
        rank_bounds_[family]=bounds=graph_.traceOrder()->rankBounds(group.first,group.stride,group.count);
      }
    return bounds;
  }
  // Whether the chain's families have nondecreasing lower bounds along its positions (backward:
  // nonincreasing upper bounds along its reversed positions) in the trace order and, while it is
  // kept, the alternate order. Computed once per chain and direction; Concurrent reads only the
  // prepared flags (PrepareConcurrentQueries). A chain the flags do not know is not monotone.
  template<bool Concurrent>
  bool monotoneChain(std::size_t chain,bool backward) {
    auto& known=monotone_[backward];
    if constexpr(Concurrent) return chain<known.size() && known[chain]==1;
    else {
      if(known.size()<chains_.chainCount())known.resize(chains_.chainCount(),-1);
      if(known[chain]<0)known[chain]=computeMonotone(chain,backward);
      return known[chain]==1;
    }
  }
  bool computeMonotone(std::size_t chain,bool backward) {
    const auto n=chains_.chainLength(chain);
    for(std::size_t p=1;p<n;++p) {
      const auto a=chains_.familyAt(chain,p-1,backward),b=chains_.familyAt(chain,p,backward);
      if(graph_.traceOrder()) {
        const auto x=rankBounds<false>(a),y=rankBounds<false>(b);
        if(backward?y.second>x.second:y.first<x.first)return false;
      }
      if(alternate_) {
        const auto x=alternate_->familyBounds(a),y=alternate_->familyBounds(b);
        if(backward?y.second>x.second:y.first<x.first)return false;
      }
    }
    return true;
  }
  const HappensBeforeGraph& graph_;std::size_t version_;HbReachabilityOptions options_;bool reverse_;
  std::shared_ptr<EventRelations> topology_owner_;EventRelations& topology_;ChainQueryIndex chains_;
  std::optional<AlternateTopologicalOrder> alternate_;std::size_t alternate_edge_count_=0;
  struct CacheEntry { bool answer;std::size_t version; };
  std::unordered_map<std::uint64_t,CacheEntry> cache_;std::deque<std::uint64_t> cache_fifo_;
  std::vector<std::pair<std::size_t,std::size_t>> rank_bounds_;HbReachabilityStats stats_;
  std::size_t prepared_version_=SIZE_MAX; // version_ at the last PrepareConcurrentQueries
  // Per direction (forward, backward) and chain: -1 unknown, 0 not monotone, 1 monotone. A flag
  // checked with the alternate order stays valid when that order is dropped (the trace-order
  // part holds alone); chains are only appended, as singletons, and start unknown.
  std::array<std::vector<std::int8_t>,2> monotone_;
};
}
bool FamilyHbReachabilityApplies(const HappensBeforeGraph& graph,const HbReachabilityOptions& options) {
  if(options.max_batch_sources==0)throw std::invalid_argument("max_batch_sources must be positive");
  if(options.index_budget_bytes<1024*1024)return false;
  if(!MostlyTemplateCompressed(graph.events()))return false;
  const EventFamilies families(graph.events());return families.families().size()*2<graph.eventCount();
}
std::unique_ptr<FamilyHbReachability> MakeFamilyHbReachability(const HappensBeforeGraph& graph,const HbReachabilityOptions& options,bool reverse) {
  return std::make_unique<FamilyIndex>(graph,options,reverse);
}
std::unique_ptr<FamilyHbReachability> TryFamilyHbReachability(const HappensBeforeGraph& graph,const HbReachabilityOptions& options,bool reverse) {
  if(!FamilyHbReachabilityApplies(graph,options))return nullptr;
  return MakeFamilyHbReachability(graph,options,reverse);
}
}  // namespace sentryward::algorithm
