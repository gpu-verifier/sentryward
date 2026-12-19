#pragma once
#include "scalar_fold_lowering_impl.hpp"

namespace sentryward::value_analysis {
namespace {

// The bytes of one scalar cell of a fold type (b/u/s/f<bits>, bf16, tf32, the 8-bit and narrower
// float formats); nullopt for any other spelling. A sub-byte cell occupies its byte.
inline std::optional<std::uint64_t> liftCellBytes(std::string_view type) {
  if(type=="bf16")return 2;
  if(type=="tf32")return 4;
  if(type=="e4m3" || type=="e5m2" || type=="ue8m0" || type=="ue4m3" || type=="e3m2" || type=="e2m3" || type=="e2m1")return 1;
  if(type.size()<2 || (type[0]!='b' && type[0]!='u' && type[0]!='s' && type[0]!='f'))return std::nullopt;
  const auto bits=exactInteger<std::uint64_t>(type.substr(1));
  if(!bits || !*bits || *bits>1024 || *bits%8)return std::nullopt;
  return *bits/8;
}

// ---- Per-iteration offsets (UnitLifting::PieceDelta; scalar_fold_lowering_impl.hpp says how they
// apply). Exact: admission proved that every member slot at site s is the representative's moved by
// the δ of s's piece, and with disjoint footprints a representative byte lies in the footprint of the
// one piece whose sites access it; a byte set that meets only pieces of one δ d therefore moves by d.
// A byte set read through index ranges or a hull is a superset of the bytes actually read: it can
// only meet more pieces, i.e. refuse.

// The index counts of the output being lifted (lift_levels) and an empty piece memo. O(body).
inline auto ScalarFoldLowering::liftContext(const s::Ref& body,const std::optional<OutputDomain>& domain) -> void {
  lift_piece_memo.clear();
  lift_levels.clear();
  if(domain)lift_levels.assign(domain->shape.begin(),domain->shape.end());
  std::vector<s::Id> work{body.node};
  std::unordered_set<s::Id> seen{body.node};
  while(!work.empty()) {
    const auto id=work.back();work.pop_back();
    const auto& node=result.graph.node(id);
    if(node.kind==s::Kind::Fold && node.fold) {
      const auto level=node.fold->binder_level;
      if(level>=lift_levels.size())lift_levels.resize(std::size_t(level)+1,0);
      lift_levels[level]=std::max(lift_levels[level],node.fold->count);
    }
    for(const auto& operand:node.operands)if(seen.insert(operand.node).second)work.push_back(operand.node);
  }
}

// An offset node's byte positions over lift_levels (u64 arithmetic without wrap-around: every
// sub-expression's range must lie in [0, 2^64), else nullopt). Affine forms keep their terms;
// Divide and Remainder by a positive literal, and products of two non-literals, keep a hull only.
// O(offset cone).
inline auto ScalarFoldLowering::offsetSpan(const s::Ref& offset,unsigned depth) const -> std::optional<OffsetSpan> {
  if(depth>64 || !offset.conversion.empty() || !offset.converted_type.empty() || !offset.pointer_provenance.empty())
    return std::nullopt;
  const auto& node=result.graph.node(offset);
  constexpr __int128 kLimit=(__int128(1)<<64);
  const auto bounded=[&](OffsetSpan span)->std::optional<OffsetSpan> {
    if(span.affine) {
      span.lo=span.hi=span.base;
      for(auto it=span.terms.begin();it!=span.terms.end();) {
        if(!it->second){it=span.terms.erase(it);continue;}
        const __int128 n=it->first<lift_levels.size()?__int128(lift_levels[it->first]):0;
        if(!n)return std::nullopt; // an unbound level
        const __int128 reach=it->second*(n-1);
        (reach<0?span.lo:span.hi)+=reach;
        ++it;
      }
    }
    if(span.lo<0 || span.hi>=kLimit || span.lo>span.hi)return std::nullopt;
    return span;
  };
  const auto literal=[](const OffsetSpan& x){return x.affine && x.terms.empty();};
  OffsetSpan span;
  switch(node.kind) {
    case s::Kind::Constant: {
      if(node.type!="u64")return std::nullopt;
      const auto value=exactInteger<std::uint64_t>(node.name);
      if(!value)return std::nullopt;
      span.base=*value;
      return bounded(std::move(span));
    }
    case s::Kind::Index:
      span.terms[node.index_level]=1;
      return bounded(std::move(span));
    case s::Kind::Operation: {
      if(node.type!="u64" || node.operands.size()!=2 || !node.attributes.empty())return std::nullopt;
      const auto a=offsetSpan(node.operands[0],depth+1),b=offsetSpan(node.operands[1],depth+1);
      if(!a || !b)return std::nullopt;
      if(node.name=="Add" || node.name=="Subtract") {
        const __int128 sign=node.name=="Add"?1:-1;
        if(a->affine && b->affine) {
          span=*a;span.base+=sign*b->base;
          for(const auto& [level,c]:b->terms)span.terms[level]+=sign*c;
        } else {
          span.affine=false;
          span.lo=sign>0?a->lo+b->lo:a->lo-b->hi;
          span.hi=sign>0?a->hi+b->hi:a->hi-b->lo;
        }
        return bounded(std::move(span));
      }
      if(node.name=="Multiply") {
        if(literal(*a) || literal(*b)) {
          const auto& c=literal(*b)?*b:*a;const auto& x=literal(*b)?*a:*b;
          span=x;
          if(span.affine) {
            span.base*=c.base;
            for(auto& [level,k]:span.terms)k*=c.base;
          } else {span.lo*=c.base;span.hi*=c.base;}
          return bounded(std::move(span));
        }
        span.affine=false;span.lo=a->lo*b->lo;span.hi=a->hi*b->hi;
        return bounded(std::move(span));
      }
      if((node.name=="Divide" || node.name=="Remainder") && literal(*b) && b->base>0) {
        span.affine=false;
        if(node.name=="Divide"){span.lo=a->lo/b->base;span.hi=a->hi/b->base;}
        else if(a->hi-a->lo<b->base && a->lo%b->base<=a->hi%b->base){span.lo=a->lo%b->base;span.hi=a->hi%b->base;}
        else {span.lo=0;span.hi=b->base-1;}
        return bounded(std::move(span));
      }
      return std::nullopt;
    }
    default:return std::nullopt;
  }
}

// The pieces of `footprint` that the bytes {x + t : x in the span, 0 <= t < width} meet; nullopt
// when they meet none (the bytes are not the representative's accesses: refused). An affine span is
// tested exactly per footprint interval that its hull overlaps (an integer feasibility search over
// its index dimensions, largest coefficient first; with the usual separated tensor strides each
// dimension has at most two candidate values); a hull-only span meets every interval it overlaps.
// O(overlapping intervals x dimensions x candidates).
inline auto ScalarFoldLowering::piecesMet(const UnitLifting::PieceFootprint& footprint,const OffsetSpan& span,std::uint64_t width) const
    -> std::optional<std::vector<std::uint32_t>> {
  __int128 base=span.base;
  std::vector<std::pair<__int128,__int128>> dims; // (coefficient > 0, count)
  if(span.affine)
    for(const auto& [level,coefficient]:span.terms) {
      const __int128 n=lift_levels.at(level);
      __int128 c=coefficient;
      if(!c || n<=1)continue;
      if(c<0){base+=c*(n-1);c=-c;}
      dims.emplace_back(c,n);
    }
  std::sort(dims.begin(),dims.end(),[](const auto& x,const auto& y){return x.first>y.first;});
  std::vector<__int128> reach(dims.size()+1,0); // reach[i]: the most dims [i, n) add
  for(std::size_t i=dims.size();i-->0;)reach[i]=reach[i+1]+dims[i].first*(dims[i].second-1);
  const auto floordiv=[](__int128 x,__int128 y){__int128 q=x/y;if((x%y) && ((x<0)!=(y<0)))--q;return q;};
  const auto ceildiv=[&](__int128 x,__int128 y){return -floordiv(-x,y);};
  // Some sum over dims [i, n) in [low, high].
  const std::function<bool(std::size_t,__int128,__int128)> feasible=[&](std::size_t i,__int128 low,__int128 high) {
    if(high<0 || low>reach[i])return false;
    if(i==dims.size())return low<=0 && 0<=high;
    const auto [c,n]=dims[i];
    const __int128 first=std::max<__int128>(0,ceildiv(low-reach[i+1],c));
    const __int128 last=std::min<__int128>(n-1,floordiv(high,c));
    for(__int128 k=first;k<=last;++k)
      if(feasible(i+1,low-c*k,high-c*k))return true;
    return false;
  };
  const __int128 lo=span.lo,end=span.hi+width;
  std::vector<std::uint32_t> met;
  auto k=std::size_t(std::upper_bound(footprint.end.begin(),footprint.end.end(),std::uint64_t(lo))-footprint.end.begin());
  for(;k<footprint.begin.size() && __int128(footprint.begin[k])<end;++k) {
    const auto piece=footprint.piece[k];
    if(std::find(met.begin(),met.end(),piece)!=met.end())continue;
    // A start x with x + width > begin and x < end: x in [begin - width + 1, end - 1].
    if(!span.affine || feasible(0,__int128(footprint.begin[k])-width+1-base,__int128(footprint.end[k])-1-base))
      met.push_back(piece);
  }
  if(met.empty())return std::nullopt;
  return met;
}

inline auto ScalarFoldLowering::pieceDelta(const UnitLifting::PieceDelta& pieces,const std::vector<std::uint32_t>& met,
    const std::string& allocation) -> std::int64_t {
  const auto d=pieces.delta.at(met.front());
  for(const auto piece:met)
    if(pieces.delta.at(piece)!=d)liftRefuse("bytes of "+allocation+" meet iterations with different offsets");
  return d;
}

inline auto ScalarFoldLowering::cellDelta(const UnitInstance& unit,s::Id cell) -> std::int64_t {
  const auto& name=result.graph.node(cell).name;
  if(!unit.pieces || (unit.delta && unit.delta->contains(name)))return deltaOf(unit,name);
  const auto found=unit.pieces->find(name);
  if(found==unit.pieces->end())return deltaOf(unit,name);
  const auto key=std::pair<const void*,s::Id>{found->second.footprint.get(),cell};
  auto memo=lift_piece_memo.find(key);
  if(memo==lift_piece_memo.end()) {
    const auto& node=result.graph.node(cell);
    const auto width=liftCellBytes(node.type);
    if(!width)liftRefuse("a cell of "+name+" of width unknown to the per-iteration offset");
    const auto span=offsetSpan(node.operands.at(0));
    if(!span)liftRefuse("a cell offset of "+name+" the per-iteration offset does not read");
    auto met=piecesMet(*found->second.footprint,*span,*width);
    if(!met)liftRefuse("a cell of "+name+" outside its pieces' footprints");
    memo=lift_piece_memo.emplace(key,std::move(*met)).first;
  }
  return pieceDelta(found->second,memo->second,name);
}

inline auto ScalarFoldLowering::regionDelta(const UnitInstance& unit,const ConstantRegion& region,
    const std::optional<OutputDomain>& domain,const s::Ref& body) -> std::int64_t {
  const auto& name=region.allocation;
  if(!unit.pieces || (unit.delta && unit.delta->contains(name)))return deltaOf(unit,name);
  const auto found=unit.pieces->find(name);
  if(found==unit.pieces->end())return deltaOf(unit,name);
  const auto key=std::pair<const void*,s::Id>{found->second.footprint.get(),static_cast<s::Id>(-1)};
  auto memo=lift_piece_memo.find(key);
  if(memo==lift_piece_memo.end()) {
    // A symbolic placement's bytes lie at atoms' values: not a byte set of the region.
    if(const auto& root=result.graph.node(body);root.kind==s::Kind::Operation && root.name==s::kPlacementOperation)
      liftRefuse("a symbolic output placement of an allocation with a per-iteration offset");
    OffsetSpan span;span.base=region.offset;
    std::uint64_t width=region.bytes;
    if(domain && domain->count) {
      width=region.bytes/domain->count;
      if(!domain->strides.empty()) {
        if(domain->strides.size()!=domain->shape.size() || lift_levels.size()<domain->shape.size())
          liftRefuse("an output domain the per-iteration offset does not read");
        for(std::size_t axis=0;axis<domain->shape.size();++axis)
          span.terms[static_cast<std::uint32_t>(axis)]+=__int128(domain->strides[axis]);
      } else width=region.bytes;
    }
    if(!width)liftRefuse("an empty output region");
    span.lo=span.hi=span.base;
    for(const auto& [level,c]:span.terms)span.hi+=c*(__int128(lift_levels.at(level))-1);
    auto met=piecesMet(*found->second.footprint,span,width);
    if(!met)liftRefuse("an output region of "+name+" outside its pieces' footprints");
    memo=lift_piece_memo.emplace(key,std::move(*met)).first;
  }
  return pieceDelta(found->second,memo->second,name);
}

// Rebuild one body for `unit`. Only nodes marked
// in `depends` (one ascending pass: node IDs are topological) are rebuilt,
// bottom-up through emitOperation, the lowering's own constant-folding path;
// `memo` shares them within the unit and hash-consing shares everything
// else. A rebuild that the unlifted construction would not produce the
// same way refuses (refuseUnliftableNode, refuseUnliftableUse). δ alone moves
// cells, never decisions, so a Fold over representative-absolute cells is
// rebuilt as it stands.
inline auto ScalarFoldLowering::instantiate(const s::Ref& root,const UnitInstance& unit,const std::vector<std::uint8_t>& depends,
                   std::unordered_map<s::Id,s::Ref>& memo) -> s::Ref {
  // A use's decorations apply on top of the rebuilt node, as graph.convert
  // and withPointer applied them to the parametric node. A folded Select
  // stands for its selected operand, which may carry its own conversion; a
  // use converting it again is not rebuilt (the unlifted convert would compose).
  const auto rebuilt=[&](const s::Ref& old) {
    if(!depends[old.node])return instantiateUse(old,unit);
    if(depends[old.node]&kKappaDependent)refuseUnliftableUse(old);
    auto value=memo.at(old.node);
    if(!old.conversion.empty() || !old.converted_type.empty()) {
      if(!value.conversion.empty() || !value.converted_type.empty())
        liftRefuse("a converted use of a folded selection");
      value.conversion=old.conversion;value.converted_type=old.converted_type;
    }
    if(!old.pointer_provenance.empty())value.pointer_provenance=old.pointer_provenance;
    return instantiateUse(value,unit);
  };
  std::vector<std::pair<s::Id,bool>> work{{root.node,false}};
  while(!work.empty()) {
    const auto [id,ready]=work.back();work.pop_back();
    if(!depends[id] || memo.contains(id))continue;
    const auto node=result.graph.node(id); // a copy: rebuilding appends nodes
    if(!ready) {
      work.emplace_back(id,true);
      for(const auto& operand:node.operands)
        if(depends[operand.node] && !memo.contains(operand.node))work.emplace_back(operand.node,false);
      continue;
    }
    const bool kappa=depends[id]&kKappaDependent;
    if(kappa)refuseUnliftableNode(node);
    s::Ref value;
    switch(node.kind) {
      case s::Kind::InputParameter: {
        const auto [axis,offset]=unitParameter(node.name);
        value=result.graph.constant(node.type,std::to_string(unit.origin[axis]+offset));
        break;
      }
      case s::Kind::InputValue: {
        // Representative-absolute (an Offset-built offset, free of input
        // parameters) moves by δ; a κ-covariant offset (symbolic read: the
        // address value graph; TMA region fragment: its origin over unit
        // parameters) is only rebuilt.
        auto offset=rebuilt(node.operands.at(0));
        if(!(depends[id]&kCovariantCell))offset=shiftOffset(offset,cellDelta(unit,id));
        value=result.graph.inputValue(node.name,offset,node.type);
        break;
      }
      case s::Kind::Operation: {
        std::vector<s::Ref> operands;operands.reserve(node.operands.size());
        for(const auto& operand:node.operands)operands.push_back(rebuilt(operand));
        const auto rebuilt_operands=operands;
        value=kappa?emitOperation(node.name,node.type,std::move(operands),node.attributes):
            result.graph.operation(node.name,node.type,std::move(operands),node.attributes);
        // The instruction image moves to the rebuilt node, unless emission simplified it away.
        if(const auto& made=result.graph.node(value);made.name==node.name && made.operands==rebuilt_operands)
          result.graph.markInstruction(value,result.graph.instructionModes(id));
        // Uses were converted from this type; a folded literal of another
        // type would change their conversion chains.
        if(result.graph.type(value)!=node.type)liftRefuse("instantiated "+node.name+" changes its type");
        break;
      }
      case s::Kind::Fold:
        value=result.graph.fold(node.fold->reducer,rebuilt(node.operands.at(0)),rebuilt(node.operands.at(1)),
            node.fold->binder_level,node.fold->count,node.type);
        break;
      default:liftRefuse("unexpected parameter-dependent "+s::kindName(node.kind));
    }
    memo.emplace(id,value);
  }
  return rebuilt(root);
}

inline auto ScalarFoldLowering::unitOrigin(const CtaCoordinates& cta) const -> CtaCoordinates {
  CtaCoordinates origin{};
  for(unsigned axis=0;axis<3;++axis) {
    const auto shape=options.unit_lifting->unit_shape[axis];
    origin[axis]=shape?cta[axis]-cta[axis]%shape:cta[axis];
  }
  return origin;
}

inline auto ScalarFoldLowering::instantiationMarks(bool moves) const -> std::vector<std::uint8_t> {
  const auto& graph=result.graph;
  std::vector<std::uint8_t> marks(graph.size());
  std::vector<bool> parametric(graph.size()); // an input parameter (not a unit's) below
  std::vector<bool> direct(graph.size());     // a unit parameter below, not under a cell
  for(s::Id id=0;id<graph.size();++id) {
    const auto& node=graph.node(id);
    std::uint8_t m=0;bool p=false,d=false;
    if(node.kind==s::Kind::InputParameter) {
      if(node.name.starts_with(kUnitCoordinatePrefix)){m|=kKappaDependent;d=true;}else p=true;
    }
    for(const auto& operand:node.operands) {
      m|=marks[operand.node]&(kKappaDependent|kCellDependent);p=p || parametric[operand.node];
      d=d || direct[operand.node];
      if(moves && !operand.pointer_provenance.empty())m|=kCellDependent;
    }
    // A cell whose offset is over an input parameter (a symbolic read) or directly over a unit
    // parameter (a TMA region fragment at its rebuilt origin, repAbsoluteCell) is κ-covariant:
    // the rebuilt offset is the member's own, so it does not move by δ. A unit parameter only
    // under another cell (an index read from such a fragment) leaves the offset's constant
    // representative-absolute.
    if(node.kind==s::Kind::InputValue) {
      if(p || d)m|=kCovariantCell;else if(moves)m|=kCellDependent;
      // A TMA region fragment's cell (its offset directly over a unit parameter, no input
      // parameter) reads the member's own bytes: its value is no arithmetic function of the
      // coordinates, so its uses are rebuilt as over a changed cell and meet no unit parameter
      // (refuseUnliftableNode, refuseUnliftableUse); the offset below it still is one.
      if(d && !p && (m&kKappaDependent))m=std::uint8_t((m&~kKappaDependent)|kCellDependent);
      d=false;
    }
    marks[id]=(m&(kKappaDependent|kCellDependent))?m:0;
    parametric[id]=p;
    direct[id]=d;
  }
  return marks;
}

// The box's runs (radices) per axis: the members' offsets from the representative along an axis, in
// unit shapes, together with 0, are {sum_r v_r s_r : 0 <= v_r < c_r} over the axis's runs r. A
// contiguous axis {0, ..., n-1} is one run (step 1, count n), and that is the only form accepted
// unless `strided`. A strided or mixed-radix set (rows k mod 4: one run of step 4; heads other than
// every 4th: step 1 count 3, then step 4 count 8) is factored greedily: the next run's step is the
// smallest offset not yet reached and its count the longest run p + j s that stays in the set for
// every reached p; the sums must be distinct and must give the whole set. Then, as for a contiguous
// box, every allocation's δ must be additive over the runs and, per run, of the mixed-radix digit
// form below. Each member is then exactly one point of the box (a bijection: the point count equals
// the member count + 1 and no point is taken twice), at coordinates origin + sum_d v_d step_d.
// O(units x (axes + δ entries) + axis offsets x runs x log): the factoring tests each reached offset
// once per candidate step value, by binary search.
inline auto ScalarFoldLowering::memberBox(const CtaCoordinates& rep,const std::vector<UnitLifting::Member>& members,bool strided) const -> std::optional<MemberBox> {
  // A per-iteration offset is no δ per allocation along a digit: such a class is copied.
  if(std::ranges::any_of(members,[](const UnitLifting::Member& member){return !member.pieces.empty();}))return std::nullopt;
  if(members.empty())return std::nullopt;
  const auto& shape=options.unit_lifting->unit_shape;
  std::vector<std::array<std::uint64_t,3>> positions;positions.reserve(members.size());
  std::array<std::vector<std::uint64_t>,3> offsets; // per axis: sorted distinct offsets, with 0
  for(const auto& member:members) {
    std::array<std::uint64_t,3> at{};
    for(unsigned axis=0;axis<3;++axis) {
      if(!shape[axis] || member.origin[axis]<rep[axis] || (member.origin[axis]-rep[axis])%shape[axis])return std::nullopt;
      at[axis]=(member.origin[axis]-rep[axis])/shape[axis];
      if(at[axis]>=(std::uint64_t(1)<<32))return std::nullopt;
      offsets[axis].push_back(at[axis]);
    }
    positions.push_back(at);
  }
  struct Run {unsigned axis;std::uint64_t step,count,stride;};
  std::vector<Run> runs;
  // Per axis, the run digits of each offset as one index (the first run fastest).
  std::array<std::vector<std::pair<std::uint64_t,std::uint64_t>>,3> index; // (offset, index), sorted
  unsigned __int128 points=1;
  for(unsigned axis=0;axis<3;++axis) {
    auto& set=offsets[axis];
    set.push_back(0);
    std::ranges::sort(set);
    set.erase(std::unique(set.begin(),set.end()),set.end());
    std::vector<std::pair<std::uint64_t,std::uint64_t>> reached{{0,0}}; // (offset, index)
    std::uint64_t span=1; // the axis's index count so far
    const auto contains=[&](std::uint64_t x){return std::ranges::binary_search(set,x);};
    while(reached.size()<set.size()) {
      std::ranges::sort(reached);
      std::uint64_t step=0;
      for(std::size_t j=0;j<set.size();++j)
        if(j>=reached.size() || reached[j].first!=set[j]){step=set[j];break;}
      if(!step)return std::nullopt;
      if(!strided && (step!=1 || (!runs.empty() && runs.back().axis==axis)))return std::nullopt;
      std::uint64_t count=1;
      while(std::ranges::all_of(reached,[&](const auto& p){
          const auto x=static_cast<unsigned __int128>(p.first)+static_cast<unsigned __int128>(step)*count;
          return x<(std::uint64_t(1)<<32) && contains(std::uint64_t(x));}))++count;
      if(count<2)return std::nullopt;
      std::vector<std::pair<std::uint64_t,std::uint64_t>> next;next.reserve(reached.size()*count);
      for(std::uint64_t v=0;v<count;++v)
        for(const auto& [x,i]:reached)next.emplace_back(x+step*v,i+span*v);
      std::ranges::sort(next);
      for(std::size_t j=1;j<next.size();++j)if(next[j].first==next[j-1].first)return std::nullopt; // sums not distinct
      if(next.size()>set.size())return std::nullopt;
      runs.push_back({axis,step,count,0});
      span*=count;reached=std::move(next);
    }
    // Every reached offset is in the set and they are distinct: with equal sizes they are the set.
    index[axis]=std::move(reached);
    points*=index[axis].size();
  }
  if(points!=members.size()+1)return std::nullopt;
  std::uint64_t total=1;
  for(auto& run:runs){run.stride=total;total*=run.count;}
  // The linear point of a member: its per-axis index, placed at the stride of the axis's first run.
  std::array<std::uint64_t,3> axis_stride{0,0,0};
  for(auto it=runs.rbegin();it!=runs.rend();++it)axis_stride[it->axis]=it->stride;
  const auto indexOf=[&](unsigned axis,std::uint64_t x)->std::uint64_t {
    const auto& list=index[axis];
    if(list.size()==1)return 0;
    const auto found=std::ranges::lower_bound(list,std::pair<std::uint64_t,std::uint64_t>{x,0});
    return found->second;
  };
  MemberBox box;std::vector<bool> seen(members.size()+1);
  std::vector<std::string> keys;
  for(const auto& [key,delta]:members.front().delta)keys.push_back(key);
  std::vector<std::vector<std::int64_t>> table(members.size()+1,std::vector<std::int64_t>(keys.size()));
  for(std::size_t i=0;i<members.size();++i) {
    const auto& at=positions[i];
    std::uint64_t linear=0;
    for(unsigned axis=0;axis<3;++axis)linear+=axis_stride[axis]*indexOf(axis,at[axis]);
    if(!linear || seen[linear] || members[i].delta.size()!=keys.size())return std::nullopt;
    seen[linear]=true;
    std::size_t k=0;
    for(const auto& [key,delta]:members[i].delta) {
      if(key!=keys[k])return std::nullopt;
      table[linear][k++]=delta;
    }
  }
  for(std::size_t linear=1;linear<table.size();++linear)
    for(std::size_t k=0;k<keys.size();++k) {
      __int128 sum=0;
      for(const auto& run:runs)sum+=table[linear/run.stride%run.count*run.stride][k];
      if(sum!=table[linear][k])return std::nullopt;
    }
  for(const auto& run:runs) {
    std::uint64_t period=1,n=run.count;
    const auto at=[&](std::uint64_t j)->const std::vector<std::int64_t>&{return table[j*period*run.stride];};
    while(n>1) {
      // The longest prefix on which every δ is linear in the digit.
      std::uint64_t p=n;
      for(std::uint64_t j=2;j<n && p==n;++j)
        for(std::size_t k=0;k<keys.size() && p==n;++k)
          if(static_cast<__int128>(at(1)[k])*j!=at(j)[k])p=j;
      if(n%p)return std::nullopt;
      for(std::uint64_t j=p;j<n;++j)
        for(std::size_t k=0;k<keys.size();++k)
          if(static_cast<__int128>(at(j-j%p)[k])+at(j%p)[k]!=at(j)[k])return std::nullopt;
      MemberDigit digit{run.axis,p,shape[run.axis]*run.step*period,{}};
      for(std::size_t k=0;k<keys.size();++k)digit.delta.emplace(keys[k],at(1)[k]);
      box.digits.push_back(std::move(digit));
      period*=p;n/=p;
    }
  }
  return box;
}

// `base` plus sum_d (digit value or Index level) x coefficient_d in `type` (the arm
// digits' part folded into the literal `constant`, or into a u64 offset by shiftOffset when
// `constant` is null); an Index is converted exactly to `type`. A negative coefficient
// subtracts: the value is a member's exact offset or coordinate, never negative.
inline auto ScalarFoldLowering::addMemberTerms(s::Ref base,std::optional<std::int64_t> constant,const std::string& type,
    const MemberBox& box,const MemberPoint& p,const std::function<std::int64_t(const MemberDigit&)>& coefficient) -> s::Ref {
  std::int64_t fixed=constant.value_or(0);
  std::vector<std::pair<std::uint32_t,std::int64_t>> terms;
  for(std::size_t d=0;d<box.digits.size();++d) {
    const auto c=coefficient(box.digits[d]);
    if(!c)continue;
    if(p.level[d])terms.emplace_back(*p.level[d],c);
    else fixed=add(fixed,mul(c,integer(p.value[d])));
  }
  if(constant)base=result.graph.constant(type,std::to_string(fixed));
  else if(fixed)base=shiftOffset(base,fixed);
  for(const auto& [level,c]:terms) {
    auto term=result.graph.index(level);
    if(type!="u64")term=result.graph.convert(term,type,"Convert");
    const auto magnitude=c<0?-static_cast<unsigned __int128>(c):static_cast<unsigned __int128>(c);
    if(magnitude!=1)term=result.graph.operation("Multiply",type,{term,result.graph.constant(type,std::to_string(std::uint64_t(magnitude)))});
    base=result.graph.operation(c<0?"Subtract":"Add",type,{base,term});
  }
  return base;
}

inline auto ScalarFoldLowering::familyMarks() const -> std::vector<std::uint8_t> {
  const auto& graph=result.graph;
  std::vector<std::uint8_t> marks(graph.size());
  for(s::Id id=0;id<graph.size();++id) {
    const auto& node=graph.node(id);
    std::uint8_t m=0;
    if(node.kind==s::Kind::InputParameter)
      m=node.name.starts_with(kUnitCoordinatePrefix)?kFamilyUnitParameter:kFamilyParametric;
    if(node.kind==s::Kind::Index || node.kind==s::Kind::Fold || node.kind==s::Kind::InputValue)m|=kFamilyRebuild;
    for(const auto& operand:node.operands) {
      m|=marks[operand.node];
      if(!operand.pointer_provenance.empty())m|=kFamilyRebuild;
    }
    if(node.kind==s::Kind::InputValue) {
      // A TMA region fragment's cell reads the member's own bytes (instantiationMarks): no unit
      // parameter reaches its uses.
      const auto offset=marks[node.operands.at(0).node];
      if((offset&kFamilyDirectKappa) && !(offset&kFamilyParametric))m&=std::uint8_t(~kFamilyKappa);
      m&=std::uint8_t(~kFamilyDirectKappa);
    }
    marks[id]=m;
  }
  return marks;
}

// `root` as one body over a member point: Index levels and Fold binders move up by
// p.shift, unit parameters become the point's unit coordinates, representative-absolute
// cells and slot constants move by the point's δ, κ-covariant cells (an input or a unit
// parameter in the offset) are only rebuilt. This is the per-member instantiation with the members'
// differences as Index terms, and it refuses lifting where instantiate does, through the
// same checks (refuseUnliftableNode, refuseUnliftableUse). A unit coordinate (an arm
// digit's part a literal) therefore reaches integral operations and conversions only,
// whose exact fixed-width values do not depend on whether they are folded, so the body is
// the representative's parametric body evaluated at each member. A use whose provenance
// names a CTA, or a slot constant moving along a dense digit, has no such form:
// MemberFamilyUnavailable (the caller copies per member). Marked nodes only, memoized per
// point.
inline auto ScalarFoldLowering::memberBody(const s::Ref& root,const MemberBox& box,const MemberPoint& p,const CtaCoordinates& rep,
                  const std::vector<std::uint8_t>& marks,std::unordered_map<s::Id,s::Ref>& memo) -> s::Ref {
  const auto decorate=[&](const s::Ref& old) {
    if(marks[old.node]&kFamilyKappa)refuseUnliftableUse(old);
    auto value=marks[old.node]&kFamilyRebuild?memo.at(old.node):old;
    if(marks[old.node]&kFamilyRebuild) {
      value.conversion=old.conversion;value.converted_type=old.converted_type;
      value.pointer_provenance=old.pointer_provenance;
    }
    if(value.pointer_provenance.empty())return value;
    const auto fields=provenanceFields(value.pointer_provenance);
    if(!fields)liftRefuse("unparsed pointer provenance");
    if(std::string_view(value.pointer_provenance).substr(fields->cta_begin,fields->cta_end-fields->cta_begin)!="none")
      throw MemberFamilyUnavailable{};
    if(const auto slot=slotAllocation(value,*fields)) {
      std::int64_t shift=0;
      for(std::size_t d=0;d<box.digits.size();++d) {
        const auto c=deltaIn(box.digits[d].delta,*slot);
        if(!c)continue;
        if(p.level[d])throw MemberFamilyUnavailable{};
        shift=add(shift,mul(c,integer(p.value[d])));
      }
      value=moveSlot(std::move(value),shift);
    }
    return value;
  };
  std::vector<std::pair<s::Id,bool>> work{{root.node,false}};
  while(!work.empty()) {
    const auto [id,ready]=work.back();work.pop_back();
    if(!(marks[id]&kFamilyRebuild) || memo.contains(id))continue;
    const auto node=result.graph.node(id); // a copy: rebuilding appends nodes
    if(!ready) {
      work.emplace_back(id,true);
      for(const auto& operand:node.operands)
        if((marks[operand.node]&kFamilyRebuild) && !memo.contains(operand.node))work.emplace_back(operand.node,false);
      continue;
    }
    std::vector<s::Ref> operands;operands.reserve(node.operands.size());
    for(const auto& operand:node.operands)operands.push_back(decorate(operand));
    if(marks[id]&kFamilyKappa)refuseUnliftableNode(node);
    s::Ref value;
    switch(node.kind) {
      case s::Kind::Index:value=result.graph.index(p.moved(node.index_level));break;
      case s::Kind::InputParameter: { // a unit parameter (the only marked ones)
        const auto [axis,offset]=unitParameter(node.name);
        value=addMemberTerms({},add(integer(rep[axis]),integer(offset)),node.type,box,p,
            [axis=axis](const MemberDigit& digit){return digit.axis==axis?integer(digit.step):std::int64_t{0};});
        break;
      }
      case s::Kind::InputValue: {
        auto offset=operands.at(0);
        // κ-covariant (over an input parameter, or directly over a unit parameter,
        // instantiationMarks): no δ.
        if(!(marks[node.operands.at(0).node]&(kFamilyParametric|kFamilyDirectKappa)))
          offset=addMemberTerms(offset,{},"u64",box,p,
              [&](const MemberDigit& digit){return deltaIn(digit.delta,node.name);});
        value=result.graph.inputValue(node.name,offset,node.type);
        break;
      }
      case s::Kind::Operation:
        value=result.graph.operation(node.name,node.type,std::move(operands),node.attributes);
        result.graph.markInstruction(value,result.graph.instructionModes(id));
        break;
      case s::Kind::Fold:
        value=result.graph.fold(node.fold->reducer,operands.at(0),operands.at(1),p.moved(node.fold->binder_level),
            node.fold->count,node.type);
        break;
      default:liftRefuse("unexpected member-dependent "+s::kindName(node.kind));
    }
    memo.emplace(id,value);
  }
  return decorate(root);
}

// Class mode, for the classes lifted as member families: their representative outputs
// that are families merge first, by consolidation's exact shifted-body merge, so every
// lifted family stands for a merged one and the lifted family graph fits the node budget.
// Two more exact forms are what make such outputs merge, and only this merge uses them:
// canonical sums (CanonicalForms::SumsAndBf16Fields: sums associated differently, as by
// the lanes of a warp butterfly) and contiguous equal rows as one two-dimensional family
// (tensor_families). Ordinary consolidation does without them, since there they enable no
// merge that pays for them: a flattened sum loses the shared partial sums the equivalence
// importer reuses, and a two-dimensional family can exceed the tensor's declared extent,
// which the comparison refuses. Both are exact identities, so the choice affects only
// representation and budgets, never values. A one-element family's stride addresses
// nothing; it is set to the element width so that adjacent ones can merge. Only outputs of
// one unit (store and value) merge with each other. O(nodes made since the last merge) for the
// merge's affine forms (merge_forms), plus the canonical forms and the pending families and their compared bodies.
// Under node pressure (collectCompletedOutputs, pending=true, `classes` null) the same merge runs
// for the pending outputs of every unit, and for the member-family classes copies-first would copy
// (instantiateClassesOnce, pending=true) for theirs, with the forms of an ordinary consolidation (typed bf16 fields, no
// canonical sums, no contiguous two-dimensional families) plus strided rows and strided runs of
// one-element outputs (consolidate_outputs.h): the representation a per-unit lowering reaches by
// consolidating its completed outputs. Returns whether any family merged.
inline auto ScalarFoldLowering::mergeRepresentativeFamilies(const std::map<CtaCoordinates,MemberBox>* classes,bool pending) -> bool {
  const auto end=result.outputs.size();
  std::map<std::pair<CtaCoordinates,CtaCoordinates>,std::vector<std::size_t>> groups;
  for(auto i=instantiated_end;i<end;++i) {
    const auto origin=i<output_ctas.size()?output_ctas[i]:OutputOrigin{};
    if(!origin.writer || !origin.value || !output_domains.contains(i) ||
       (classes && !classes->contains(unitOrigin(*origin.writer))))continue;
    groups[{unitOrigin(*origin.writer),unitOrigin(*origin.value)}].push_back(i);
  }
  std::vector<std::size_t> owners;
  for(const auto& [units,indices]:groups)owners.insert(owners.end(),indices.begin(),indices.end());
  canonicalizeOutputs(owners,pending?CanonicalForms::Bf16Fields:CanonicalForms::SumsAndBf16Fields);
  std::vector<bool> merged(end-instantiated_end);
  std::vector<std::pair<std::size_t,std::vector<s::OutputFamily>>> replacements;
  // One set of affine forms for every group's merge (the graph only grows in between), kept in
  // merge_forms across the merges of this lowering: a collection between two merges carries them to
  // its new epoch (collectKeepingForms), so a merge computes the forms and shape signatures of the
  // nodes made since the last one only, not of the whole graph and every pending body again; any
  // other collection starts them afresh (MergeForms::observed). The same forms, so the same merges.
  auto& forms=merge_forms;
  for(const auto& [units,indices]:groups) {
    if(indices.size()<2)continue;
    std::vector<s::OutputFamily> families;families.reserve(indices.size());
    for(const auto i:indices) {
      auto family=output_domains.at(i).family(result.outputs[i]);
      if(family.shape==std::vector<std::uint64_t>{1})family.strides_bytes={family.element_bytes};
      families.push_back(std::move(family));
    }
    if(!s::mergeOutputFamilies(result.graph,families,
        {.tensor_families=!pending,.strided_rows=pending,.strided_runs=pending},forms))continue;
    for(const auto i:indices)merged[i-instantiated_end]=true;
    replacements.emplace_back(indices.front(),std::move(families));
  }
  if(replacements.empty())return false;
  std::vector<ScalarFoldOutput> outputs;std::vector<OutputOrigin> origins;
  std::vector<std::optional<OutputDomain>> domains;
  for(auto i=instantiated_end;i<end;++i) {
    if(merged[i-instantiated_end])continue;
    outputs.push_back(result.outputs[i]);origins.push_back(i<output_ctas.size()?output_ctas[i]:OutputOrigin{});
    if(const auto found=output_domains.find(i);found!=output_domains.end())domains.emplace_back(found->second);
    else domains.emplace_back();
  }
  for(const auto& [first,families]:replacements)
    for(const auto& family:families) {
      OutputDomain domain(family.shape,family.strides_bytes);
      if(!family.element_bytes || domain.count>UINT64_MAX/family.element_bytes)
        fail("scalar_fold_prerequisite","merged output payload overflow");
      outputs.push_back({{family.allocation,family.offset,domain.count*family.element_bytes},family.body});
      origins.push_back(output_ctas[first]);domains.emplace_back(std::move(domain));
    }
  result.outputs.resize(instantiated_end);output_ctas.resize(instantiated_end);
  output_domains.erase(output_domains.lower_bound(instantiated_end),output_domains.end());
  for(std::size_t k=0;k<outputs.size();++k) {
    if(domains[k])output_domains.emplace(result.outputs.size(),std::move(*domains[k]));
    result.outputs.push_back(std::move(outputs[k]));output_ctas.push_back(origins[k]);
  }
  return true;
}

// Whether per-member copies of a class's pending outputs (values `roots`) fit the node
// budget. A copy rebuilds the moving nodes below its outputs; a rebuilt node is new only
// where something below it changes for the member: a unit parameter, a cell of an
// allocation the member moves (δ ≠ 0) or a decorated (renamed or moved) use. These are
// counted per member over the marked part in topological order, an upper bound of the
// copies' new nodes, stopping once `total` + count exceeds the budget. `total` is the graph
// these copies are added to (with the copies counted before); advanced only when they fit.
// O(marked part x log + min(members x marked part, budget)).
inline auto ScalarFoldLowering::copiesFit(const std::vector<UnitLifting::Member>& members,const std::vector<s::Ref>& roots,
               const std::vector<std::uint8_t>& moving,std::uint64_t& planned) const -> bool {
  const auto& graph=result.graph;
  std::vector<std::uint8_t> state(graph.size()); // bit 0: in the marked part; bit 1: changed
  std::vector<s::Id> part,work;
  for(const auto& root:roots)if(moving[root.node] && !state[root.node]){state[root.node]=1;work.push_back(root.node);}
  while(!work.empty()) {
    const auto id=work.back();work.pop_back();part.push_back(id);
    for(const auto& operand:graph.node(id).operands)
      if(moving[operand.node] && !state[operand.node]){state[operand.node]=1;work.push_back(operand.node);}
  }
  std::sort(part.begin(),part.end());
  std::uint64_t total=planned;
  for(const auto& member:members) {
    for(const auto id:part) {
      const auto& node=graph.node(id);
      bool changed=node.kind==s::Kind::InputParameter;
      if(node.kind==s::Kind::InputValue && !(moving[id]&kCovariantCell)) {
        const auto delta=member.delta.find(node.name);
        changed=delta==member.delta.end() || delta->second;
      }
      for(const auto& operand:node.operands)
        changed=changed || (state[operand.node]&2) || !operand.pointer_provenance.empty();
      if(changed) {
        state[id]|=2;
        if(++total>options.max_nodes)return false;
      }
    }
    for(const auto id:part)state[id]&=1;
  }
  planned=total;
  return true;
}

// Class mode: every pending output is a representative's. A class whose units fill a member
// box is lifted as member families (ScalarFoldOptions::copies_first false, the default): its
// representative families merge first (with the canonical forms when copies-first would lift it
// as member families too, else with a per-unit consolidation's forms), then each output becomes
// one family per arm point:
// digits that move its bytes by a positive δ, and leave a placement's atoms in place, are the
// family's outer dimensions (outermost first, their δ the strides); the others are arms,
// enumerated in unit order, each arm family standing for all members at that point
// (index-function arms become pull arms, the last outermost); an output with no dense digit, or
// a body without a family form, is copied. Every other class gets a copy per member,
// instantiated at its origin, δ and CTA ids, its region moved by δ(allocation), and the
// representative's own body is instantiated for its coordinate. The output's unit is its
// store's (its records must lie in one unit). Exact: copies and member families are two
// representations of the same member bodies, so the choice changes representation and cost,
// never values; a member family's cost does not grow with the class's member count.
//
// The copies-first order (copies_first true, for diagnosis, and the fallbacks below) copies
// each class whose copies fit the node budget (copiesFit) and lifts only the others with a
// member box as member families. copiesFit counts the rebuilt nodes of the moving part, not
// the nodes a rebuild adds besides (offset terms of moved cells, emitted simplifications, moved
// regions), so copies it admits can still exceed the budget. When they do and the class being
// copied has a member box, the lifting is redone from the pending outputs as they were, with
// every class that has a member box lifted as member families.
//
// Member families first, the copies-first decision is still made (copiesFit per class and
// together, as copies-first makes it) and recorded (Lifting::copies_fit): when a member-family
// lifting runs over the node budget (a canonical-sum merge can lose shared partial sums) while
// copies-first would copy some of its classes, it is redone copies-first in the same way
// (FamiliesOverBudget), and the driver's comparison fallback (run_pipeline.hpp) uses the flag.
// Abandoned lifts are unreachable, are not counted (lift_discarded) and go at the collection
// that follows. Cost: two marking passes, the copies' count per class (O(min(members x marked
// part, budget)) each, as copies-first), and for member-family classes one member box, the
// merge and one more marking pass; then per family the marked part of its body per arm point
// (memoized per point), or, per copy, the moving part (κ, cells, renamed uses) memoized per
// unit. The lifted graph is bounded by the node budget (liftBudget); at the end of the
// lowering, only the nodes the lifting adds are, and the kept graph is (lift_base). A redone
// lifting costs at most the budget's worth of abandoned nodes plus one more lifting.
inline auto ScalarFoldLowering::instantiateClasses() -> void {
  const auto end=result.outputs.size();
  const std::vector<ScalarFoldOutput> outputs(result.outputs.begin()+instantiated_end,result.outputs.end());
  const std::vector<OutputOrigin> origins=output_ctas;
  const std::map<std::size_t,OutputDomain> domains(output_domains.lower_bound(instantiated_end),output_domains.end());
  auto start=result.graph.size();
  const auto restore=[&] {
    result.outputs.resize(instantiated_end);
    result.outputs.insert(result.outputs.end(),outputs.begin(),outputs.end());
    output_ctas=origins;
    output_domains.erase(output_domains.lower_bound(instantiated_end),output_domains.end());
    output_domains.insert(domains.begin(),domains.end());
    lift_discarded+=result.graph.size()-start;start=result.graph.size();
    if(result.outputs.size()!=end)throw std::logic_error("lifting retry: pending outputs not restored");
  };
  if(!options.copies_first) {
    try {
      instantiateClassesOnce(true,true);
      return;
    } catch(const FamiliesOverBudget&) {restore();}
  }
  try {
    instantiateClassesOnce(false);
  } catch(const CopiesOverBudget&) {
    restore();
    instantiateClassesOnce(true);
  }
}

// One lifting attempt (instantiateClasses). `boxes_first`: every class with a member box is
// lifted as member families; otherwise only classes whose copies do not fit (copiesFit), and
// copies over the budget of a class with a member box throw CopiesOverBudget. With
// `family_fallback` (boxes_first only), a lifting over the budget while the copies-first
// decision would copy some boxed class throws FamiliesOverBudget.
inline auto ScalarFoldLowering::instantiateClassesOnce(bool boxes_first,bool family_fallback) -> void {
  const auto& lifting=*options.unit_lifting;
  auto kappa=instantiationMarks(false),moving=instantiationMarks(true);
  std::map<CtaCoordinates,std::vector<s::Ref>> roots;
  for(auto i=instantiated_end;i<result.outputs.size();++i)
    if(i<output_ctas.size() && output_ctas[i].writer)roots[unitOrigin(*output_ctas[i].writer)].push_back(result.outputs[i].value);
  std::map<CtaCoordinates,MemberBox> boxes;
  // A class whose copies do not fit on their own takes its member box. The copies of the other
  // classes share the one budget: when they do not fit together, each of them takes its box too
  // (copying some and not others would depend on the order of the classes). Boxes first, every
  // class with a box takes it; the same decision is made only to record whether copies-first
  // would copy some boxed class (`copyable`).
  std::vector<CtaCoordinates> copied;
  std::set<CtaCoordinates> copyable; // boxes first: the boxed classes copies-first would copy
  // Classes whose only member box is strided (memberBox with `strided`): lifted on it member
  // families first; copied copies-first (copies_first: strided boxes are not taken), so that the
  // comparison fallback can compare those copies.
  std::set<CtaCoordinates> strided_only,strided_copied;
  std::uint64_t together=result.graph.size();bool fit=true;
  for(const auto& [rep,values]:roots) {
    const auto found=lifting.members.find(rep);
    if(found==lifting.members.end())continue;
    auto alone=std::uint64_t(result.graph.size());
    const bool fits=copiesFit(found->second,values,moving,alone);
    if(boxes_first || !fits) {
      // Strided boxes only for copies over the budget, and not copies-first.
      const bool strided=!fits && !options.copies_first;
      if(auto box=memberBox(rep,found->second,strided)) {
        if(strided && !memberBox(rep,found->second))strided_only.insert(rep);
        boxes.emplace(rep,std::move(*box));
        if(fits)copyable.insert(rep);
      } else if(!fits && options.copies_first && memberBox(rep,found->second,true))strided_copied.insert(rep);
      if(!boxes_first || !fits)continue;
    } else copied.push_back(rep);
    fit=fit && copiesFit(found->second,values,moving,together);
  }
  if(!boxes_first && !fit)for(const auto& rep:copied)
    if(auto box=memberBox(rep,lifting.members.at(rep)))boxes.emplace(rep,std::move(*box));
  if(!boxes_first || !fit)copyable.clear();
  if(boxes_first && !options.copies_first)result.lifting.copies_fit=result.lifting.copies_fit || !copyable.empty();
  struct RetryScope {bool& flag;~RetryScope(){flag=false;}} family_scope{family_retry};
  family_retry=family_fallback && !copyable.empty();
  if(!boxes.empty()) {
    // The classes copies-first lifts as member families merge their representative families
    // with the canonical forms (mergeRepresentativeFamilies says why). The ones it would copy
    // merge with the forms of a per-unit lowering's consolidation (pending), the representation
    // their copies reach: canonical sums would flatten sums the equivalence import matches as
    // written (an RN-FMA log1pf expansion's u + 1) or whose shared partial sums it reuses.
    // Both are exact; only the representation differs.
    std::map<CtaCoordinates,MemberBox> canonical,ordinary;
    for(const auto& [rep,box]:boxes)(copyable.contains(rep)?ordinary:canonical).emplace(rep,box);
    if(!canonical.empty())mergeRepresentativeFamilies(&canonical);
    if(!ordinary.empty())mergeRepresentativeFamilies(&ordinary,true);
    kappa=instantiationMarks(false);moving=instantiationMarks(true);
  }
  const auto marks=boxes.empty()?std::vector<std::uint8_t>{}:familyMarks();
  std::map<CtaCoordinates,std::unordered_map<s::Id,s::Ref>> own,copies;
  std::map<std::tuple<CtaCoordinates,std::vector<bool>,std::size_t>,std::unordered_map<s::Id,s::Ref>> points;
  std::map<CtaCoordinates,bool> boxed; // copied classes: whether they have a member box
  std::set<CtaCoordinates> lifted;     // classes with an output lifted as member families
  // Reduced outputs (liftReducedOutput): their hulls, family marks (made on first use) and memos.
  std::vector<ReducedHull> hulls;
  std::vector<LiftedReduced> reduced_records;
  std::vector<std::uint8_t> reduced_marks=marks;
  std::map<CtaCoordinates,std::map<std::vector<std::uint64_t>,std::unordered_map<s::Id,s::Ref>>> reduced_memos;
  const auto end=result.outputs.size();
  for(auto i=instantiated_end;i<end;++i) {
    const auto origin=i<output_ctas.size()?output_ctas[i]:OutputOrigin{};
    if(!origin.writer)liftRefuse("an output has no unit, or its records lie in more than one unit");
    const auto rep=unitOrigin(*origin.writer);
    const auto parametric=result.outputs[i].value;
    const auto region=result.outputs[i].region;
    if(kappa.at(parametric.node) && (!origin.value || unitOrigin(*origin.value)!=rep))
      liftRefuse("an output over unit parameters is stored by another unit");
    std::optional<OutputDomain> domain;
    if(const auto found=output_domains.find(i);found!=output_domains.end())domain=found->second;
    if(reducedPartial(parametric)) {
      liftReducedOutput(i,rep,domain,hulls,reduced_records,reduced_marks,kappa,own[rep],reduced_memos[rep]);
      continue;
    }
    if(const auto found=lifting.members.find(rep);found!=lifting.members.end()) {
      if(const auto box=boxes.find(rep);box!=boxes.end() && memberFamilies(i,box->second,rep,domain,marks,points)) {
        lifted.insert(rep);
        continue;
      }
      // Copies of a class with a member box that run over the budget are redone as member
      // families (copy_retry: limit and the check below throw CopiesOverBudget).
      if(!boxes_first && !boxes.contains(rep)) {
        auto known=boxed.find(rep);
        if(known==boxed.end())known=boxed.emplace(rep,memberBox(rep,found->second).has_value()).first;
        copy_retry=known->second;
      }
      struct CopyScope {bool& flag;~CopyScope(){flag=false;}} scope{copy_retry};
      // Members with a per-iteration offset read this output's index ranges (liftContext).
      if(std::ranges::any_of(found->second,[](const UnitLifting::Member& member){return !member.pieces.empty();}))
        liftContext(parametric,domain);
      for(const auto& member:found->second) {
        const UnitInstance unit{member.origin,&member.delta,&member.ctas,member.pieces.empty()?nullptr:&member.pieces};
        auto body=instantiate(parametric,unit,moving,copies[member.origin]);
        auto moved=region;
        moved.offset=shiftRegion(region,domain,regionDelta(unit,region,domain,parametric));
        if(domain)output_domains.emplace(result.outputs.size(),*domain);
        result.outputs.push_back({std::move(moved),std::move(body)});
        if(copy_retry && countedNodes()>options.max_nodes)throw CopiesOverBudget{};
        liftBudget();
      }
    }
    auto body=parametric;
    if(kappa.at(parametric.node))body=instantiate(parametric,{rep,nullptr,nullptr},kappa,own[rep]);
    result.outputs[i].value=std::move(body);
  }
  // Lifted reduced outputs of different classes that meet: merged when they are one element
  // family, else refused (mergeReducedClasses).
  mergeReducedClasses(hulls,reduced_records);
  result.lifting.member_family_classes+=lifted.size();
  for(const auto& [rep,has_box]:boxed)result.lifting.copied_box_classes+=has_box;
  for(const auto& rep:strided_only)result.lifting.strided_box_classes+=lifted.contains(rep);
  for(const auto& rep:strided_copied)result.lifting.strided_copied_classes+=!lifted.contains(rep);
  instantiated_end=result.outputs.size();output_ctas.clear();
}

// Output i as member families over `box` (instantiateClasses); false when no digit is dense
// or a body has no family form. The arm points are enumerated with the innermost arm digit
// fastest (unit order); the first replaces output i, the others are appended.
inline auto ScalarFoldLowering::memberFamilies(std::size_t i,const MemberBox& box,const CtaCoordinates& rep,const std::optional<OutputDomain>& domain,
    const std::vector<std::uint8_t>& marks,
    std::map<std::tuple<CtaCoordinates,std::vector<bool>,std::size_t>,std::unordered_map<s::Id,s::Ref>>& points) -> bool {
  const auto parametric=result.outputs[i].value;
  const auto region=result.outputs[i].region;
  std::vector<std::string> atoms;
  if(const auto& root=result.graph.node(parametric);root.kind==s::Kind::Operation && root.name==s::kPlacementOperation)
    for(std::size_t k=1;k<root.operands.size();++k) {
      // An element function's atom (atomCell) is an operation whose first operand chain ends at its cell.
      auto atom=root.operands[k];
      for(std::size_t depth=0;depth<4 && result.graph.node(atom).kind==s::Kind::Operation &&
          !result.graph.node(atom).operands.empty();++depth)atom=result.graph.node(atom).operands[0];
      atoms.push_back(result.graph.node(atom).name);
    }
  std::vector<bool> dense(box.digits.size());
  MemberPoint point;point.level.resize(box.digits.size());point.value.resize(box.digits.size());
  std::vector<std::uint64_t> shape,strides;
  for(std::size_t d=box.digits.size();d-->0;) {
    const auto& digit=box.digits[d];
    dense[d]=deltaIn(digit.delta,region.allocation)>0 &&
        std::ranges::all_of(atoms,[&](const std::string& atom){return !deltaIn(digit.delta,atom);});
    if(!dense[d])continue;
    point.level[d]=static_cast<std::uint32_t>(shape.size());
    shape.push_back(digit.count);strides.push_back(std::uint64_t(deltaIn(digit.delta,region.allocation)));
  }
  if(shape.empty())return false;
  point.shift=static_cast<std::uint32_t>(shape.size());
  std::uint64_t width=region.bytes;
  if(domain) {
    width=region.bytes/domain->count;
    shape.insert(shape.end(),domain->shape.begin(),domain->shape.end());
    if(domain->strides.empty())strides.push_back(width);
    else strides.insert(strides.end(),domain->strides.begin(),domain->strides.end());
  }
  const OutputDomain layout(shape,strides);
  if(layout.count>UINT64_MAX/width)fail("index_representation_overflow","member family payload overflow");
  std::uint64_t arms=1;
  for(std::size_t d=0;d<box.digits.size();++d)if(!dense[d])arms*=box.digits[d].count;
  std::vector<std::pair<ConstantRegion,s::Ref>> families;families.reserve(arms);
  try {
    for(std::size_t arm=0;arm<arms;++arm) {
      std::int64_t moved=0;
      for(std::size_t d=0,rest=arm;d<box.digits.size();++d) {
        if(dense[d])continue;
        point.value[d]=rest%box.digits[d].count;rest/=box.digits[d].count;
        moved=add(moved,mul(deltaIn(box.digits[d].delta,region.allocation),integer(point.value[d])));
      }
      auto family=region;family.bytes=layout.count*width;
      family.offset=shiftRegion(family,layout,moved);
      families.emplace_back(family,memberBody(parametric,box,point,rep,marks,points[{rep,dense,arm}]));
      liftBudget();
    }
  } catch(const MemberFamilyUnavailable&) {return false;}
  for(std::size_t arm=0;arm<arms;++arm) {
    auto& [family,body]=families[arm];
    const auto at=arm?result.outputs.size():i;
    output_domains.insert_or_assign(at,layout);
    if(arm)result.outputs.push_back({family,body});
    else result.outputs[i]={family,body};
  }
  return true;
}


// prior (op) next for a lifted reduced element: floating operations ideal-real (marked synthesized),
// integer ones exact (as reductionStep). O(1).
inline auto ScalarFoldLowering::combineReduced(const std::string& name,const std::string& type,const s::Ref& prior,
    const s::Ref& next) -> s::Ref {
  const bool floating=type.starts_with('f') || type.starts_with("bf");
  if(!floating)return emitOperation(name,type,{prior,next});
  auto combined=emitOperation(name,type,{prior,next},"ideal_arithmetic");
  result.graph.markInstruction(combined,s::instruction_mode::synthesized);
  return combined;
}

// The lifted reduced outputs of one consolidation (records[k] beside hulls[k], liftReducedOutput)
// against each other and against the earlier consolidations' (reduced_hulls).
// Meeting is decided on the bytes the outputs cover, exactly: a family's elements are
// offset + sum_k i_k strides_k (i_k < shape_k), `width` bytes each; the axes that continue a
// contiguous run (stride equal to the run's length, in increasing stride order) form one block,
// and the other axes are expanded into the blocks' begin offsets. Two outputs meet when two of
// their blocks overlap. (A byte hull is used instead for an allocation whose blocks
// would number more than kExactReducedSpans: it covers the blocks, so it can only make more
// outputs meet; a meeting that is not merged refuses lifting, never a verdict.)
// Each connected group of meeting outputs is merged into one output when it is one element
// family split over classes:
//   - every member of the group is of this consolidation (an earlier consolidation's output is
//     already final: refused) and of a different class (two outputs of one class: refused);
//   - all have the same family region (allocation, offset, bytes), the same layout (shape and
//     strides), element width and type, the same operation, and the same base (the same initial
//     cell expression: the graph is hash-consed, so equal Refs are the same expression);
//   - a member with a fold over its reducing digit has a Sum, Max or Min reducer and binds the
//     level just above the layout (as liftReducedOutput builds it).
// The merged element is then base (op) C_1 (op) ... (op) C_m, built as a chain: each class's
// Fold(acc, contributions, level, count) takes the previous classes' result as its initial value
// (a fold binds its body, not its initial; Fold(I, B) = I (op) B_0 (op) ... for Sum, Max and Min),
// or combineReduced(acc, contributions) without a fold. Exact: by liftReducedOutput's argument each
// class's term at a layout point holds exactly the contributions of the class's units to that
// element; the classes are disjoint sets of units; a unit of a class outside the group has no
// contribution there (its outputs' blocks do not meet the group's); so the chain holds the base and
// every contribution exactly once, and the operation is commutative and associative (ideal-real
// for a floating add). Any other meeting refuses lifting. The merged output replaces the
// group's first output; the others are removed (their indices and output domains renumbered).
// Cost: O(N log N) for the N blocks (at most kExactReducedSpans per allocation, else one hull per
// output), O(group) chain nodes per merge, O(outputs) renumbering when something merged.
inline auto ScalarFoldLowering::mergeReducedClasses(std::vector<ReducedHull>& hulls,std::vector<LiftedReduced>& records) -> void {
  if(hulls.size()!=records.size())fail("scalar_fold_prerequisite","reduced output records lost their hulls");
  constexpr std::uint64_t kExactReducedSpans=std::uint64_t{1}<<22;
  constexpr auto kEarlier=std::numeric_limits<std::size_t>::max();
  // The blocks of record k: (begin, end) offsets, or none when they number more than `room`.
  const auto blocks=[&](const LiftedReduced& r,std::uint64_t room)->std::optional<std::vector<std::pair<std::uint64_t,std::uint64_t>>> {
    std::vector<std::size_t> order(r.shape.size());
    for(std::size_t k=0;k<order.size();++k)order[k]=k;
    std::ranges::sort(order,[&](std::size_t a,std::size_t b){return r.strides[a]<r.strides[b];});
    unsigned __int128 run=r.width;
    std::size_t outer=0;
    for(;outer<order.size();++outer) {
      const auto k=order[outer];
      if(r.shape[k]==1)continue;
      if(r.strides[k]!=run)break;
      run*=r.shape[k];
    }
    std::vector<std::pair<std::uint64_t,std::uint64_t>> axes; // (count, stride) of the expanded axes
    std::uint64_t count=1;
    for(auto j=outer;j<order.size();++j) {
      const auto k=order[j];
      if(r.shape[k]==1)continue;
      if(r.shape[k]>room/count)return std::nullopt;
      count*=r.shape[k];axes.emplace_back(r.shape[k],r.strides[k]);
    }
    std::vector<std::pair<std::uint64_t,std::uint64_t>> out;out.reserve(count);
    std::vector<std::uint64_t> digit(axes.size());
    for(std::uint64_t n=0;n<count;++n) {
      unsigned __int128 begin=r.family.offset;
      for(std::size_t a=0;a<axes.size();++a)begin+=static_cast<unsigned __int128>(digit[a])*axes[a].second;
      if(begin+run>UINT64_MAX)liftRefuse("a reduced output's elements leave the 64-bit offset domain");
      out.emplace_back(static_cast<std::uint64_t>(begin),static_cast<std::uint64_t>(begin+run));
      for(std::size_t a=0;a<axes.size() && ++digit[a]==axes[a].first;++a)digit[a]=0;
    }
    return out;
  };
  // Per allocation: (begin, end, owner): a record index, or kEarlier for an earlier consolidation.
  std::map<std::string,std::vector<std::tuple<std::uint64_t,std::uint64_t,std::size_t>>> spans;
  for(const auto& [allocation,list]:reduced_hulls)
    for(const auto& [begin,stop]:list)spans[allocation].emplace_back(begin,stop,kEarlier);
  std::map<std::string,std::vector<std::size_t>> owners;
  for(std::size_t k=0;k<records.size();++k)owners[std::get<0>(hulls[k])].push_back(k);
  for(const auto& [allocation,list]:owners) {
    auto& items=spans[allocation];
    std::uint64_t room=kExactReducedSpans;
    std::vector<std::vector<std::pair<std::uint64_t,std::uint64_t>>> exact;exact.reserve(list.size());
    bool fits=true;
    for(const auto k:list) {
      auto b=blocks(records[k],room);
      if(!b){fits=false;break;}
      room-=b->size();exact.push_back(std::move(*b));
    }
    for(std::size_t j=0;j<list.size();++j) {
      const auto k=list[j];
      if(fits)for(const auto& [begin,stop]:exact[j])items.emplace_back(begin,stop,k);
      else items.emplace_back(std::get<1>(hulls[k]),std::get<2>(hulls[k]),k);
    }
  }
  // Components of meeting outputs (union-find over the owners of overlapping spans).
  std::vector<std::size_t> parent(records.size()+1);
  for(std::size_t k=0;k<parent.size();++k)parent[k]=k;
  const auto node=[&](std::size_t owner){return owner==kEarlier?records.size():owner;};
  const auto root=[&](std::size_t x){while(parent[x]!=x)x=parent[x]=parent[parent[x]];return x;};
  std::map<std::string,std::vector<std::pair<std::uint64_t,std::uint64_t>>> kept;
  for(auto& [allocation,items]:spans) {
    std::ranges::sort(items);
    auto& out=kept[allocation];
    for(std::size_t first=0;first<items.size();) {
      auto last=first+1;
      auto reach=std::get<1>(items[first]);
      while(last<items.size() && std::get<0>(items[last])<reach) {
        parent[root(node(std::get<2>(items[last])))]=root(node(std::get<2>(items[first])));
        reach=std::max(reach,std::get<1>(items[last]));++last;
      }
      // The kept spans: the run's union, coalesced with an adjacent previous one.
      const auto begin=std::get<0>(items[first]);
      if(!out.empty() && out.back().second==begin)out.back().second=reach;
      else out.emplace_back(begin,reach);
      first=last;
    }
  }
  std::map<std::size_t,std::vector<std::size_t>> groups;
  for(std::size_t k=0;k<records.size();++k)groups[root(k)].push_back(k);
  std::vector<std::size_t> removed;
  for(auto& [top,group]:groups) {
    const auto& allocation=std::get<0>(hulls[group.front()]);
    if(root(records.size())==top)liftRefuse("reduced outputs of different classes meet in "+allocation);
    if(group.size()<2)continue;
    std::set<CtaCoordinates> reps;
    for(const auto k:group)
      if(!reps.insert(records[k].rep).second)liftRefuse("reduced outputs of different classes meet in "+allocation);
    std::ranges::sort(group,[&](std::size_t a,std::size_t b){return records[a].output<records[b].output;});
    const auto& head=records[group.front()];
    for(const auto k:group) {
      const auto& r=records[k];
      const bool same=r.family==head.family && r.shape==head.shape && r.strides==head.strides &&
          r.width==head.width && r.type==head.type && r.name==head.name && r.base==head.base &&
          (!r.level || (r.reducer && *r.level==r.shape.size()));
      if(!same)liftRefuse("reduced outputs of different classes meet in "+allocation);
    }
    auto merged=head.base;
    for(const auto k:group) {
      const auto& r=records[k];
      merged=r.level?result.graph.fold(*r.reducer,merged,r.contributions,*r.level,r.count,r.type):
          combineReduced(r.name,r.type,merged,r.contributions);
    }
    result.outputs[head.output].value=merged;
    for(std::size_t g=1;g<group.size();++g)removed.push_back(records[group[g]].output);
    result.lifting.merged_reduced_classes+=group.size()-1;
  }
  reduced_hulls=std::move(kept);
  if(removed.empty())return;
  std::ranges::sort(removed);
  std::vector<ScalarFoldOutput> outputs;outputs.reserve(result.outputs.size()-removed.size());
  std::map<std::size_t,OutputDomain> domains;
  for(std::size_t i=0,r=0;i<result.outputs.size();++i) {
    if(r<removed.size() && removed[r]==i){++r;continue;}
    if(const auto found=output_domains.find(i);found!=output_domains.end())domains.emplace(outputs.size(),found->second);
    outputs.push_back(std::move(result.outputs[i]));
  }
  result.outputs=std::move(outputs);output_domains=std::move(domains);
}

// A reduced output in lifting mode (kReducedPartial(P, base), reducedOutput), lifted exactly as one
// member family without enumerating the members. Rule: in the class of representative `rep` with
// member box B, a digit d of B moves the element's allocation by δ_d. A digit with δ_d = 0 is a
// reducing digit: its units combine into the same elements (their regions do not move); a digit with
// δ_d > 0 is dense (the family's own axis, as memberFamilies). Then the element at a dense point holds
//     base (op) Fold_{j < count_d}(P instantiated at the member j steps along the reducing digit)
// for one reducing digit (Reducer Sum for Add, Max, Min), or base (op) P without one. Exact: the units
// of the class at a dense point are exactly the points of the reducing digit; each combines its own
// contributions P (the representative's P instantiated at that member, as memberBody instantiates
// every member body: unit parameters to the member's coordinates, cells moved by δ), and the
// operation is commutative and associative (ideal-real for a floating add), so the element is base
// combined with every contribution in any grouping. The base is the element's initial cell; it must
// be the same cell at every point of the reducing digit (checked: its body is the same whether the
// digit is a level or 0). Refused (liftRefuse, a per-unit restart): no member box, a per-iteration
// offset, more than one reducing digit, a digit with δ < 0 or that moves an atom (arms), a layout
// whose dense points overlap (two units' elements would meet without combining), bitwise operations
// (no Fold reducer), a member body without a family form, and, checked after consolidation, any two
// lifted reduced outputs (other classes, or a class without members) whose byte hulls meet: one
// would lack the other's contributions. Cost: one memberBody of P and two of the base per output
// (memoized per class and point), O(digits) for the layout; the members are never enumerated.
inline auto ScalarFoldLowering::liftReducedOutput(std::size_t i,const CtaCoordinates& rep,const std::optional<OutputDomain>& domain,
    std::vector<ReducedHull>& hulls,std::vector<LiftedReduced>& records,std::vector<std::uint8_t>& marks,
    const std::vector<std::uint8_t>& kappa,
    std::unordered_map<s::Id,s::Ref>& own,std::map<std::vector<std::uint64_t>,std::unordered_map<s::Id,s::Ref>>& memos) -> void {
  const auto root=result.outputs[i].value;
  const auto region=result.outputs[i].region;
  const auto node=result.graph.node(root); // a copy: building appends nodes
  const auto name=node.attributes,type=node.type;
  if(node.operands.size()!=2)fail("scalar_fold_prerequisite","malformed reduced output partial");
  const auto partial=node.operands[0],base=node.operands[1];
  if(!domain)liftRefuse("a reduced output without an output domain");
  const auto width=region.bytes/domain->count;
  const auto hull=[&](const ConstantRegion& at,const OutputDomain& layout) {
    unsigned __int128 last=at.offset+width;
    for(std::size_t axis=0;axis<layout.shape.size();++axis)
      last+=static_cast<unsigned __int128>(layout.shape[axis]-1)*(layout.strides.empty()?width:layout.strides[axis]);
    if(last>UINT64_MAX)liftRefuse("a reduced output's hull leaves the 64-bit offset domain");
    hulls.emplace_back(at.allocation,at.offset,static_cast<std::uint64_t>(last));
  };
  const auto& lifting=*options.unit_lifting;
  const auto found=lifting.members.find(rep);
  if(found==lifting.members.end()) {
    // A class without members: base (op) P at the representative's own unit.
    auto body=kappa.at(root.node)?instantiate(root,{rep,nullptr,nullptr},kappa,own):root;
    const auto inst=result.graph.node(body);
    result.outputs[i].value=combineReduced(name,type,inst.operands.at(1),inst.operands.at(0));
    hull(region,*domain);
    records.push_back({i,rep,name,type,std::nullopt,inst.operands.at(1),inst.operands.at(0),std::nullopt,1,width,region,
        domain->shape,domain->strides.empty()?std::vector<std::uint64_t>{width}:domain->strides});
    return;
  }
  const auto box=memberBox(rep,found->second);
  if(!box)liftRefuse("a reduced output of a class without a member box");
  std::optional<s::Reducer> reducer;
  if(name=="Add")reducer=s::Reducer::Sum;
  else if(name=="Maximum")reducer=s::Reducer::Max;
  else if(name=="Minimum")reducer=s::Reducer::Min;
  std::optional<std::size_t> fold;
  MemberPoint point;point.level.resize(box->digits.size());point.value.resize(box->digits.size());
  std::vector<std::uint64_t> shape,strides;
  for(std::size_t d=box->digits.size();d-->0;) {
    const auto delta=deltaIn(box->digits[d].delta,region.allocation);
    if(!delta) {
      if(fold)liftRefuse("two member digits combine into one reduced output");
      fold=d;continue;
    }
    if(delta<0)liftRefuse("a member digit moves a reduced output down");
    point.level[d]=static_cast<std::uint32_t>(shape.size());
    shape.push_back(box->digits[d].count);strides.push_back(std::uint64_t(delta));
  }
  if(fold && !reducer)liftRefuse("a reduced output combined across members by a bitwise operation");
  point.shift=static_cast<std::uint32_t>(shape.size());
  const auto rank=static_cast<std::uint32_t>(domain->shape.size());
  shape.insert(shape.end(),domain->shape.begin(),domain->shape.end());
  if(domain->strides.empty())strides.push_back(width);
  else strides.insert(strides.end(),domain->strides.begin(),domain->strides.end());
  const OutputDomain layout(shape,strides);
  if(layout.count>UINT64_MAX/width)fail("index_representation_overflow","reduced member family payload overflow");
  // Injective: each axis, in increasing stride order, steps past everything the smaller ones span.
  {
    std::vector<std::size_t> order(shape.size());
    for(std::size_t k=0;k<order.size();++k)order[k]=k;
    std::ranges::sort(order,[&](std::size_t a,std::size_t b){return strides[a]<strides[b];});
    unsigned __int128 span=width;
    for(const auto k:order) {
      if(shape[k]==1)continue;
      if(strides[k]<span)liftRefuse("the members' reduced output elements overlap without a common reducing digit");
      span+=static_cast<unsigned __int128>(strides[k])*(shape[k]-1);
    }
  }
  if(marks.empty())marks=familyMarks();
  // Memo key per point: `rank`, the reducing digit and the level of every digit (or none).
  std::vector<std::uint64_t> key{rank,fold?*fold:UINT64_MAX};
  for(const auto& level:point.level)key.push_back(level?*level:UINT64_MAX);
  auto fixed_key=key;fixed_key.push_back(0);key.push_back(1);
  s::Ref body,base_body,contribution_body;
  try {
    auto fixed=point;
    if(fold) {
      fixed.value[*fold]=0;
      point.level[*fold]=point.shift+rank;
      point.binder_from=rank;point.binder_extra=1;
    }
    auto& at_level=memos[key];
    auto& at_fixed=memos[fixed_key];
    const auto base_fixed=memberBody(base,*box,fixed,rep,marks,at_fixed);
    auto contributions=memberBody(partial,*box,point,rep,marks,at_level);
    if(fold) {
      const auto base_level=memberBody(base,*box,point,rep,marks,at_level);
      if(!(base_level==base_fixed))liftRefuse("a reduced output's base cell moves along its reducing digit");
      body=result.graph.fold(*reducer,base_fixed,contributions,point.shift+rank,box->digits[*fold].count,type);
    } else body=combineReduced(name,type,base_fixed,contributions);
    base_body=base_fixed;contribution_body=contributions;
  } catch(const MemberFamilyUnavailable&) {liftRefuse("a reduced output's member body has no family form");}
  auto family=region;family.bytes=layout.count*width;
  family.offset=shiftRegion(family,layout,0);
  output_domains.insert_or_assign(i,layout);
  result.outputs[i]={family,body};
  hull(family,layout);
  records.push_back({i,rep,name,type,reducer,base_body,contribution_body,
      fold?std::optional<std::uint32_t>(point.shift+rank):std::nullopt,fold?box->digits[*fold].count:1,width,family,
      layout.shape,layout.strides});
  liftBudget();
}

} // namespace
} // namespace sentryward::value_analysis
