#pragma once
#include "input_contract.hpp"
#include "scoped_predicate.hpp"
#include <variant>
namespace rg {
// Arena-scoped predicates and immutable context: use one context per comparison.
struct Interval {
  std::optional<Q> lower, upper;
  bool lower_inclusive = true, upper_inclusive = true;
};
struct Finite {};
struct InputElementAssumption {
  std::string input, interpretation;
  std::variant<Interval, Finite> property;
  std::string reason = "caller-provided premise";
  InputRegion region = {}; // the covered bytes (input_contract.hpp); whole_object by default
};
struct PredicateAssumption { Id predicate = invalid; }; // Boolean node in this comparison's Arena
using Assumption = std::variant<InputElementAssumption, PredicateAssumption, ScopedPredicateAssumption>;
using AssumptionSet = std::vector<Assumption>;
struct InputCorrespondence {
  std::string reference, kernel, shared;
};
// Exact values of selected initial-memory elements, in the common logical
// coordinate system. These are explicit premises, not expression/node rewrites.
// The caller establishes the input correspondence and read-only lifetime.
struct FixedInputElement {
  std::string input, interpretation;
  std::vector<Z> coordinates;
  Q value;
  std::string reason;
};
// The most fixed elements one verified input supplies (fixed_input::decode_verified). It also bounds
// the unrolling of a Fold over a fixed table (Importer::fixed_table_unroll_limit).
inline constexpr size_t fixed_input_element_limit = 4096;
struct FixedInputKey {
  std::string input, interpretation;
  std::vector<Z> coordinates;
  bool operator==(const FixedInputKey &) const = default;
};
struct FixedInputKeyHash {
  size_t operator()(const FixedInputKey &key) const {
    size_t h=std::hash<std::string>{}(key.input);
    mix(h,std::hash<std::string>{}(key.interpretation));
    for(const Z &coordinate:key.coordinates)
      mix(h,boost::multiprecision::hash_value(coordinate));
    return h;
  }
};
enum class NumericalSemantics { IdealRealExactWord };
struct EquivalenceContext {
  std::vector<InputCorrespondence> inputs;
  AssumptionSet assumptions;
  std::vector<FixedInputElement> fixed_inputs;
  NumericalSemantics semantics = NumericalSemantics::IdealRealExactWord;
};
// Prepared once. JSON belongs to the mapping adapter, not the public context.
struct PreparedContext {
  InputContract contract;
  std::unordered_set<Id> predicates;
  mutable std::unordered_set<Id> applied_predicates;
  PreparedScopedPredicates scoped_predicates;
  std::map<std::pair<std::string,std::string>,Interval> intervals;
  std::vector<FixedInputElement> fixed_inputs;
  std::unordered_map<FixedInputKey,size_t,FixedInputKeyHash> fixed_lookup;
  std::unordered_map<std::string,std::unordered_set<std::string>> fixed_input_types;
  mutable std::vector<size_t> reference_fixed_inputs;
  mutable std::vector<bool> fixed_input_used_by_reference;
  // The same for reads of the optimized (kernel) side.
  mutable std::vector<size_t> kernel_fixed_inputs;
  mutable std::vector<bool> fixed_input_used_by_kernel;
  PreparedContext(Arena &a, const EquivalenceContext &context) {
    if(context.semantics != NumericalSemantics::IdealRealExactWord)
      throw Unsupported("unsupported numerical semantics");
    fixed_inputs.reserve(context.fixed_inputs.size());
    fixed_lookup.reserve(context.fixed_inputs.size());
    for(const auto &entry:context.fixed_inputs) {
      static const std::set<std::string> types{"u8","u16","u32","u64","s8","s16","s32","s64"};
      if(entry.input.empty() || entry.reason.empty() || entry.coordinates.empty() ||
         !types.contains(entry.interpretation))
        throw Unsupported("fixed input requires identity, integer type, coordinates and provenance");
      if(std::any_of(entry.coordinates.begin(),entry.coordinates.end(),[](const Z &v){return v<0;}))
        throw Unsupported("negative fixed input coordinate");
      unsigned bits=std::stoul(entry.interpretation.substr(1));
      Q lo=entry.interpretation[0]=='s'?Q(-pow2(bits-1)):Q(0);
      Q hi=entry.interpretation[0]=='s'?Q(pow2(bits-1)-1):Q(pow2(bits)-1);
      if(entry.value.denominator()!=1 || entry.value<lo || entry.value>hi)
        throw Unsupported("fixed input literal outside declared integer type");
      FixedInputKey key{entry.input,entry.interpretation,entry.coordinates};
      if(!fixed_lookup.emplace(std::move(key),fixed_inputs.size()).second)
        throw Unsupported("duplicate fixed input coordinate/type");
      fixed_input_types[entry.input].insert(entry.interpretation);
      fixed_inputs.push_back(entry);
    }
    fixed_input_used_by_reference.resize(fixed_inputs.size(),false);
    fixed_input_used_by_kernel.resize(fixed_inputs.size(),false);
    for(const auto &entry:context.assumptions) {
      if(const auto *p=std::get_if<PredicateAssumption>(&entry)) {
        if(p->predicate>=a.nodes.size()) throw Unsupported("predicate outside comparison Arena");
        const auto &n=a.nodes[p->predicate];
        if(p->predicate==a.zero) throw Unsupported("inconsistent assumptions: false predicate");
        if(p->predicate!=a.one && n.op!="compare") throw Unsupported("assumption requires a Boolean comparison");
        std::vector<Id> work{p->predicate};std::unordered_set<Id> seen;
        while(!work.empty()) {
          Id id=work.back();work.pop_back();if(!seen.insert(id).second)continue;
          const auto &node=a.nodes[id];
          if(node.op=="var" || node.op=="fold") throw Unsupported("predicate assumption has an unscoped binder");
          work.insert(work.end(),node.args.begin(),node.args.end());
        }
        if(n.op=="compare") {
          static const std::map<std::string,std::string> inverse{{"eq","ne"},{"ne","eq"},{"lt","ge"},{"ge","lt"},{"le","gt"},{"gt","le"}};
          Id opposite=a.compare(inverse.at(n.tag),n.args[0],n.args[1]);
          if(predicates.contains(opposite)) throw Unsupported("inconsistent assumptions: opposite predicates");
        }
        predicates.insert(p->predicate);
      } else if (const auto *p=std::get_if<ScopedPredicateAssumption>(&entry)) {
        scoped_predicates.add(a,*p);
      } else {
        const auto &e=std::get<InputElementAssumption>(entry);
        InputContract::Rule r{e.input,e.interpretation,e.reason,false,{},{},{},e.region};
        if(e.input.empty() || e.reason.empty()) throw Unsupported("input premise needs input and provenance");
        static const std::set<std::string> types{"u8","u16","u32","u64","s8","s16","s32","s64","f16","bf16","f32","f64","e4m3","e5m2","e8m0"};
        if(!types.contains(e.interpretation)) throw Unsupported("unsupported input premise interpretation");
        r.finite=true;
        if(const auto *interval=std::get_if<Interval>(&e.property)) {
          auto key=std::pair(e.input,e.interpretation);
          Interval combined=*interval;
          if(auto old=intervals.find(key);old!=intervals.end()) {
            const auto &prior=old->second;
            if(prior.lower && (!combined.lower || *prior.lower>*combined.lower)) {
              combined.lower=prior.lower;combined.lower_inclusive=prior.lower_inclusive;
            } else if(prior.lower && combined.lower && *prior.lower==*combined.lower)
              combined.lower_inclusive &= prior.lower_inclusive;
            if(prior.upper && (!combined.upper || *prior.upper<*combined.upper)) {
              combined.upper=prior.upper;combined.upper_inclusive=prior.upper_inclusive;
            } else if(prior.upper && combined.upper && *prior.upper==*combined.upper)
              combined.upper_inclusive &= prior.upper_inclusive;
          }
          intervals[key]=combined;
          interval=&intervals.at(key);
          auto lo=interval->lower, hi=interval->upper;
          if(!lo && !hi) throw Unsupported("empty interval premise");
          if(lo && hi && (*lo>*hi || (*lo==*hi && (!interval->lower_inclusive || !interval->upper_inclusive))))
            throw Unsupported("inconsistent assumptions: empty interval");
          bool integer=e.interpretation[0]=='s' || e.interpretation[0]=='u';
          if(integer) {
            unsigned bits=std::stoul(e.interpretation.substr(1));
            Q bottom=e.interpretation[0]=='s'?Q(-pow2(bits-1)):Q(0);
            Q top=e.interpretation[0]=='s'?Q(pow2(bits-1)-1):Q(pow2(bits)-1);
            if(lo) { Z v=-floorq(-*lo); if(!interval->lower_inclusive && Q(v)==*lo) ++v; lo=Q(v); }
            if(hi) { Z v=floorq(*hi); if(!interval->upper_inclusive && Q(v)==*hi) --v; hi=Q(v); }
            lo=lo?std::max(*lo,bottom):bottom;hi=hi?std::min(*hi,top):top;
            if(*lo>*hi) throw Unsupported("inconsistent assumptions: no representable integer");
          }
          // Closed hull is sound for open real bounds. One-sided bounds are
          // retained below and intersected with any bounds already known at reads.
          r.lower=lo;r.upper=hi;
          if(lo && hi) r.range=std::pair(*lo,*hi);
        }
        auto key=std::pair(r.object,r.element_type);
        auto [it,inserted]=contract.rules.emplace(key,r);
        if(!inserted) {
          auto &old=it->second;
          // Premises on different byte regions of one object/type are not one rule.
          if(!(old.region==r.region)) throw Unsupported("conflicting input premise regions: "+r.object+" "+r.element_type);
          if(r.lower) old.lower=old.lower?std::max(*old.lower,*r.lower):r.lower;
          if(r.upper) old.upper=old.upper?std::min(*old.upper,*r.upper):r.upper;
          if(old.lower && old.upper) {
            if(*old.lower>*old.upper) throw Unsupported("inconsistent assumptions: disjoint intervals");
            old.range=std::pair(*old.lower,*old.upper);
          }
        }
      }
    }
    for(const auto &entry:fixed_inputs)
      if(const auto *rule=contract.find(entry.input,entry.interpretation))
        if((rule->lower && entry.value<*rule->lower) ||
           (rule->upper && entry.value>*rule->upper) ||
           (rule->range && (entry.value<rule->range->first || entry.value>rule->range->second)))
          throw Unsupported("fixed input conflicts with input interval");
  }
  // Decided-branch premises (branch_premises.hpp): a Boolean comparison the input's user branch
  // decision makes true on every analysed input. Like a predicate assumption it reads as 1; its opposite
  // comparison (eq/ne, lt/ge, le/gt on the same operands, built by Arena::compare) reads as 0. Empty unless the
  // comparison adds branch premises, so apply() reads every other comparison as without them.
  std::unordered_set<Id> refuted;
  mutable std::unordered_set<Id> applied_refutations;
  // The branch premises among `predicates`: the counterexample probe checks a witness against the decided branch
  // conditions themselves (check_conditions, with its repair), not against these copies.
  std::unordered_set<Id> branch_premises;
  void add_branch_premise(Arena &a, Id predicate) {
    static const std::map<std::string,std::string> inverse{{"eq","ne"},{"ne","eq"},{"lt","ge"},{"ge","lt"},{"le","gt"},{"gt","le"}};
    const auto &n=a.nodes[predicate];
    if(n.op!="compare" || n.args.size()!=2 || !inverse.contains(n.tag))
      throw Unsupported("branch premise requires a Boolean comparison");
    const Id opposite=a.compare(inverse.at(n.tag),n.args[0],n.args[1]);
    if(predicates.contains(opposite) || refuted.contains(predicate) || opposite==predicate)
      throw Unsupported("inconsistent assumptions: opposite branch premises");
    predicates.insert(predicate);
    branch_premises.insert(predicate);
    refuted.insert(opposite);
  }
  Id apply(Arena &a, Id node) const {
    if(predicates.contains(node)) { applied_predicates.insert(node);return a.one; }
    if(!refuted.empty() && refuted.contains(node)) { applied_refutations.insert(node);return a.zero; }
    return scoped_predicates.apply(a,node);
  }
  // O(rank) hashing and expected O(1) lookup; never scans the configured array.
  // One symbolic coordinate is resolved only by affine_read; any other symbolic coordinate remains
  // symbolic. An exact singleton bound is sufficient because it proves the coordinate independently
  // of this premise.
  // `optimized`: the read is the kernel side's; its uses are recorded separately.
  std::optional<Id> fixed_read(Arena &a,const std::string &input,
                              const std::string &interpretation,
                              const std::vector<Id> &coordinates,bool kernel=false) const {
    if(fixed_lookup.empty())return {};
    const auto input_types=fixed_input_types.find(input);
    if(input_types==fixed_input_types.end() || !input_types->second.contains(interpretation))return {};
    FixedInputKey key{input,interpretation,{}};
    key.coordinates.reserve(coordinates.size());
    std::optional<size_t> free;
    for(size_t i=0;i<coordinates.size();++i) {
      const Id coordinate=coordinates[i];
      auto value=a.value(coordinate);
      const auto &bounds=a.nodes[coordinate].bounds;
      if(!value && bounds && bounds->first==bounds->second)value=bounds->first;
      if(!value && !free){free=i;key.coordinates.push_back(0);continue;}
      if(!value || value->denominator()!=1 || *value<0)return {};
      key.coordinates.push_back(value->numerator());
    }
    if(free)return affine_read(a,key,coordinates[*free],*free,kernel);
    auto found=fixed_lookup.find(key);
    if(found==fixed_lookup.end())return {};
    return use(a,found->second,kernel);
  }
  // A read at one symbolic coordinate x (the others constant) whose proven integer bounds [lo, hi]
  // lie inside the fixed table, where the table is affine over [lo, hi]: v(x) = v(lo) + s (x - lo)
  // for every integer x there. The read is that affine expression, exact for every value x can take
  // (e.g. an arange slot table at a batch coordinate, or equal-length cu_seqlens). O(hi - lo + 1)
  // lookups, at most fixed_input_element_limit; any gap or non-affine table declines (none of the
  // table's elements become used).
  std::optional<Id> affine_read(Arena &a,FixedInputKey key,Id x,size_t position,bool kernel) const {
    const auto &bounds=a.nodes[x].bounds;
    if(!bounds || !a.known_bits(x).integer)return {};
    // A coordinate over a reduction binder stays a read: the importer unrolls a Fold over a fixed table
    // read at its binder into the table's elements (unrolls_fixed_table_fold), which needs the read.
    for(const Id v:a.nodes[x].free) {
      const auto &tag=a.nodes[v].tag;
      if(tag.find(":binder:")!=std::string::npos || tag.find("shared-binder")!=std::string::npos)return {};
    }
    const Z lo=-floorq(-bounds->first),hi=floorq(bounds->second);
    if(lo<0 || hi<=lo || hi-lo+1>Z(fixed_input_element_limit))return {};
    std::vector<size_t> entries;
    for(Z k=lo;k<=hi;++k) {
      key.coordinates[position]=k;
      const auto found=fixed_lookup.find(key);
      if(found==fixed_lookup.end())return {};
      entries.push_back(found->second);
    }
    const Q first=fixed_inputs[entries[0]].value,step=fixed_inputs[entries[1]].value-first;
    for(size_t k=2;k<entries.size();++k)
      if(fixed_inputs[entries[k]].value!=first+step*Q(Z(k)))return {};
    for(const auto entry:entries)(void)use(a,entry,kernel);
    ++a.stats[kernel?"optimized_fixed_input_affine_reads":"fixed_input_affine_reads"];
    if(step==0)return a.constant(first);
    return a.add({a.constant(first-step*Q(lo)),a.mul({a.constant(step),x})});
  }
  // Records the use of fixed element `index` on its side; its value.
  Id use(Arena &a,size_t index,bool kernel) const {
    const auto &entry=fixed_inputs[index];
    if(kernel) {
      if(!fixed_input_used_by_kernel[index]) {
        fixed_input_used_by_kernel[index]=true;
        kernel_fixed_inputs.push_back(index);
      }
      ++a.stats["optimized_fixed_input_reads_substituted"];
      return a.constant(entry.value);
    }
    if(!fixed_input_used_by_reference[index]) {
      fixed_input_used_by_reference[index]=true;
      reference_fixed_inputs.push_back(index);
    }
    ++a.stats["fixed_input_reads_substituted"];
    return a.constant(entry.value);
  }
};
inline void bind_context_inputs(J &mapping,const EquivalenceContext &context) {
  std::set<std::pair<std::string,std::string>> seen;
  for(const auto &binding:context.inputs) {
    if(binding.shared.empty()) throw Unsupported("empty shared input identity");
    for(const auto &[side,raw]:{std::pair("left_inputs",binding.reference),std::pair("right_inputs",binding.kernel)}) {
      if(raw.empty() || !seen.emplace(side,raw).second) throw Unsupported("duplicate or empty input binding");
      auto &table=mapping[side]["allocations"];
      if(table.contains(raw) && table[raw]!=binding.shared) throw Unsupported("conflicting input correspondence");
      table[raw]=binding.shared;
    }
  }
}
} // namespace rg
