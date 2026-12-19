#pragma once
#include "scalar_fold_lowering_impl.hpp"
#include <typeinfo>

namespace sentryward::value_analysis {
namespace {

// ---- Sibling members -----------------------------------------------------------------------------
// A lane butterfly whose partner lane is not affine in the lane (shfl.sync.idx from lane ^ 2^s) makes
// the value IR keep each lane's instruction sequence as its own node, whose instances are the warps.
// A read after a transpose through shared memory then has members that read *different nodes*
// (member m of lane 0's reader reads the node of lane m): no member map of one node binds them, and
// the template read declines ("template read crosses read-from member or payload domains").
//
// A sibling-member use projects such a read once for the whole member domain. Its column is the
// members' concrete source Values, one per binder value t of one binder level, and the context index
// is that binder. The projection walks the members' values in parallel, one node per member:
// - every member's node must have the same operation (type, name, attributes), result index, result
//   type and operand count; the operand lists form the children of the next level (a column whose
//   members are one Value is that Value, exactly);
// - a literal operand must be the same literal in every member (projection rules read the first
//   member's literals);
// - a coordinate whose values differ between members is written as an exact function of t: affine in
//   t, or affine in t xor a constant (lane ^ 2^s), checked at every member;
// - a read is followed through its stored pieces (read-slice patterns) member by member; the source
//   byte offset must be the same in every member; immutable initial bytes of one allocation are the
//   cell at an address that is an exact function of t, as above;
// - a WarpMatMul (sm80 mma.sync; one fixed element of its 16x8 product) is the same product over
//   the columns of the members' operands: its signature is the same in every member (as for any
//   operation), so its fragment layout (which operand slot and byte hold each A, B and C element)
//   is the operation's own and not the member's; only the operands' member coordinates differ;
// - anything else refuses (compact_view_unsupported), never a verdict.
// Exactness: by induction over the walk, the expression built for a column, read at binder value t,
// is the value of that column's member t: the same operation over operands that are exact per member,
// and leaves that are checked at every member. Nothing is extrapolated.
// Cost: one projection per distinct column (memoized by the column's Values); O(members) per node
// for the checks and the column keys. The members are those of one binder level (at most
// kMaxSiblingMembers); no per-member projection.
// Monotone: the route runs only where the template read would otherwise refuse (as its last step,
// after its own refinements found nothing).

inline auto ScalarFoldLowering::siblingExactUse(const v::Value& value) -> std::shared_ptr<const IndexedSourceUse> {
  auto [entry,inserted]=sibling_exact_uses.try_emplace(value);
  if(inserted)entry->second=std::make_shared<IndexedSourceUse>(IndexedSourceUse{value,
      IndexedSourceUse::Kind::Exact,{},{}});
  return entry->second;
}

// One use per distinct column, interned by the column's Values. Its identity (projection keys) is
// its binding: the column's first Value and its interning number; the column itself is kept beside
// the use (sibling_columns), not as child uses. O(members) per lookup.
inline auto ScalarFoldLowering::siblingUse(const std::vector<v::Value>& values) -> std::shared_ptr<const IndexedSourceUse> {
  auto [entry,inserted]=sibling_uses.try_emplace(values);
  if(inserted) {
    auto binding=std::make_shared<IndexedValueBinding>(IndexedValueBinding{values.front(),
        std::int64_t(sibling_uses.size()),0,{}});
    entry->second=std::make_shared<IndexedSourceUse>(IndexedSourceUse{values.front(),
        IndexedSourceUse::Kind::SiblingMember,std::move(binding),{}});
    sibling_columns.emplace(entry->second.get(),&entry->first);
  }
  return entry->second;
}

// The column `values` (member t = values[t], t the binder of `level`) projected at `offset`: one
// Value for every member is that Value, exactly; otherwise a sibling-member use.
inline auto ScalarFoldLowering::projectSiblingColumn(const std::vector<v::Value>& values,unsigned level,const Offset& offset,
    const v::ElementType& desired) -> s::Ref {
  if(std::all_of(values.begin()+1,values.end(),[&](const v::Value& x){return x==values.front();}))
    return inUse({},[&]{return project(values.front(),offset,desired);});
  Offset member;member.terms[level]=1;
  return inContext(std::make_shared<IndexedContext>(IndexedContext{std::move(member),siblingUse(values)}),
      [&]{return project(values.front(),offset,desired);});
}

// An exact Offset in the binder t of `level` (t in [0, values.size())) whose value at every t is
// values[t]: affine in t, or affine in t xor c for a constant c. t xor c = t + sum over the set bits
// 2^b of c of 2^b (1 - 2 bit_b(t)), with bit_b(t) = (t / 2^b) mod 2 (t >= 0). Every member is
// checked; none otherwise. O(members x candidates), candidates below the next power of two of the
// member count (at most kMaxSiblingXor members).
inline auto ScalarFoldLowering::siblingInteger(const std::vector<std::int64_t>& v,unsigned level) const -> std::optional<Offset> {
  const auto n=v.size();
  if(!n)return std::nullopt;
  const auto fit=[&](auto&& u)->std::optional<std::pair<std::int64_t,std::int64_t>> {
    if(n==1)return std::pair{std::int64_t{0},v[0]};
    const __int128 du=__int128(u(1))-__int128(u(0));
    if(!du)return std::nullopt;
    const __int128 dv=__int128(v[1])-__int128(v[0]);
    if(dv%du)return std::nullopt;
    const __int128 a=dv/du,b=__int128(v[0])-a*__int128(u(0));
    if(a<INT64_MIN || a>INT64_MAX || b<INT64_MIN || b>INT64_MAX)return std::nullopt;
    for(std::size_t i=0;i<n;++i)if(a*__int128(u(i))+b!=__int128(v[i]))return std::nullopt;
    return std::pair{std::int64_t(a),std::int64_t(b)};
  };
  Offset t;t.terms[level]=1;
  if(const auto f=fit([](std::size_t i){return std::int64_t(i);})) {
    Offset r(f->second);
    if(f->first)r.terms[level]=f->first;
    return r;
  }
  if(n>kMaxSiblingXor)return std::nullopt;
  const auto span=std::bit_ceil(std::uint64_t(n));
  for(std::uint64_t c=1;c<span;++c)
    if(const auto f=fit([c](std::size_t i){return std::int64_t(std::uint64_t(i)^c);})) {
      Offset x=t;
      for(unsigned b=0;(std::uint64_t{1}<<b)<=c;++b)if((c>>b)&1) {
        const auto bit=remainder(quotient(t,std::uint64_t{1}<<b),2);
        x=plus(x,plus(Offset(std::int64_t{1}<<b),times(bit,-(std::int64_t{2}<<b))));
      }
      return plus(Offset(f->second),times(x,f->first));
    }
  return std::nullopt;
}

// The bytes [lo, lo + width) read by every member's Load (readers[t]): immutable initial bytes of one
// allocation (a cell at an exact address in t), or the stored pieces of the first member's read-slice
// patterns, each a column of the members' source Values at one source byte offset, packed in PTX's
// little-endian order. `optional_route`: a read without that shape is nothing (the caller keeps its
// own refusal); otherwise it refuses. O(members x pieces) pattern lookups.
inline auto ScalarFoldLowering::siblingLoad(const std::vector<v::Value>& readers,unsigned level,std::uint64_t lo,std::uint64_t width,
    const v::ElementType& desired,bool optional_route) -> std::optional<s::Ref> {
  const auto decline=[&](const std::string& why)->std::optional<s::Ref> {
    if(optional_route)return std::nullopt;
    fail("compact_view_unsupported","sibling member read: "+why);
  };
  if(!width || width>(std::uint64_t{1}<<20) || desired.width()!=8*width)return decline("read slice is not whole bytes");
  for(const auto& r:readers) {
    const MemoryInstance key{r.nodeId(),r.instanceIndex()};
    const auto* load=dynamic_cast<const v::LoadOp*>(&input.definingNode(r).operation());
    if(!load || !r.isBare() || load->attributes().region_offset ||
       memory.reduced_reads.contains(key) || memory.symbolic_initial_reads.contains(key))
      return decline("member read is not a plain read of stored or initial bytes");
  }
  // Immutable initial bytes: every member's read is an initial-memory symbol of one allocation.
  const auto initialOf=[&](const v::Value& r)->std::optional<InitialMemorySymbol> {
    const MemoryInstance key{r.nodeId(),r.instanceIndex()};
    if(auto family=memory.initialRead(key))return family;
    if(const auto found=memory.normalizedRead(key))
      if(const auto* symbol=std::get_if<const InitialMemorySymbol*>(&*found))return **symbol;
    return std::nullopt;
  };
  if(const auto first=initialOf(readers.front())) {
    std::vector<std::int64_t> addresses;addresses.reserve(readers.size());
    for(const auto& r:readers) {
      const auto initial=initialOf(r);
      if(!initial || initial->region.allocation!=first->region.allocation)
        return decline("members read different allocations");
      if(lo>initial->region.bytes || width>initial->region.bytes-lo ||
         initial->region.offset>std::uint64_t(INT64_MAX)-lo)
        fail("scalar_fold_invalid_index","sibling member read exceeds its initial-memory region");
      addresses.push_back(std::int64_t(initial->region.offset+lo));
    }
    const auto address=siblingInteger(addresses,level);
    if(!address)return decline("member addresses are not affine in the member (nor in the member xor a constant)");
    return repAbsoluteCell(first->region.allocation,offsetValue(*address),desired.toString());
  }
  // Stored pieces: consecutive read-slice patterns of the first member (one piece when one pattern
  // holds every requested byte); every member must have a pattern at each piece.
  std::vector<std::pair<std::uint64_t,std::uint64_t>> pieces; // result byte, bytes
  const MemoryInstance first{readers.front().nodeId(),readers.front().instanceIndex()};
  for(std::uint64_t at=lo;at<lo+width;) {
    const auto* p=memory.readSlicePattern(first,at,pieces.empty()?width:1);
    if(!p && pieces.empty())p=memory.readSlicePattern(first,at,1);
    if(!p || p->result_offset+p->bytes<=at)return decline("member read has no stored pieces");
    const auto end=std::min<std::uint64_t>(lo+width,p->result_offset+p->bytes);
    pieces.emplace_back(at,end-at);at=end;
  }
  if(pieces.size()>1 && width>8)return decline("assembled member read wider than 8 bytes");
  std::vector<std::vector<v::Value>> columns(pieces.size());
  std::vector<std::int64_t> bytes(pieces.size());
  for(std::size_t k=0;k<pieces.size();++k) {
    const auto [at,size]=pieces[k];
    for(std::size_t t=0;t<readers.size();++t) {
      const auto& r=readers[t];
      const auto* p=memory.readSlicePattern({r.nodeId(),r.instanceIndex()},at,size);
      if(!p)return decline("a member has no stored piece where the first has one");
      const auto i=__int128(r.instanceIndex())-__int128(p->first.instance);
      const auto member=__int128(p->source.instanceIndex())+__int128(p->source_instance_stride)*i;
      const auto byte=__int128(p->source_offset)-__int128(p->result_offset)+__int128(at)+__int128(p->byte_stride)*i;
      if(member<0 || member>=__int128(input.definingNode(p->source).instanceCount()) || byte<0 || byte>INT64_MAX)
        return decline("member piece outside its source");
      if(t && bytes[k]!=std::int64_t(byte))return decline("members read different bytes of their sources");
      bytes[k]=std::int64_t(byte);
      const auto source=std::size_t(member)==p->source.instanceIndex()?p->source:memberValue(p->source,std::size_t(member));
      columns[k].push_back(input.canonicalInterpretation(source));
    }
  }
  if(pieces.size()==1)return projectSiblingColumn(columns[0],level,Offset(bytes[0]),desired);
  std::vector<std::pair<std::uint64_t,s::Ref>> fields;
  for(std::size_t k=0;k<pieces.size();++k)
    fields.emplace_back(pieces[k].first-lo,projectSiblingColumn(columns[k],level,Offset(bytes[k]),
        bit(unsigned(8*pieces[k].second))));
  return packLittleEndian(fields,desired);
}

// The last route of a template read (projectMemberTemplate), after the base declined and its
// refinements found nothing: the members (base + step x t, t the binder of one level) read the
// bytes [lo, lo + width) of other nodes. Their reads are projected as sibling members (above).
// Nothing when the read does not have that shape (the caller then keeps its own refusal).
inline auto ScalarFoldLowering::siblingMemberRead(const v::Value& value,const Offset& position,std::int64_t lo,
    std::uint64_t width,const v::ElementType& desired) -> std::optional<s::Ref> {
  if(spatial_count || position.expression || position.terms.size()!=1 || position.base<0 || lo<0 || !width ||
     !value.isBare())return std::nullopt;
  const auto [level,step]=*position.terms.begin();
  if(level>=domains.size() || step<=0 || domains[level]<2 || domains[level]>kMaxSiblingMembers)return std::nullopt;
  const auto& node=input.definingNode(value);
  std::vector<v::Value> readers;readers.reserve(domains[level]);
  for(std::uint64_t t=0;t<domains[level];++t) {
    const auto member=__int128(position.base)+__int128(step)*t;
    if(member>=__int128(node.instanceCount()))return std::nullopt;
    readers.push_back(memberValue(value,std::size_t(member)));
  }
  return siblingLoad(readers,level,std::uint64_t(lo),width,desired,true);
}

// Projection under a sibling-member use (projectImpl): the use's column at the
// context index. A column that is not the use's own (another binder offset or stride, or a
// sub-domain) is re-entered as its own column; one Value for every member is that Value.
inline auto ScalarFoldLowering::projectSiblings(v::Value value,const Offset& offset,const v::ElementType& desired) -> s::Ref {
  (void)value;
  const auto use=indexed_context->use;
  const auto& index=indexed_context->index;
  const auto& children=*sibling_columns.at(use.get());
  const auto refuse=[&](const std::string& why){fail("compact_view_unsupported","sibling member read: "+why);};
  if(index.expression || index.terms.size()>1)refuse("member index is not affine in one binder");
  if(index.terms.empty()) {
    if(index.base<0 || std::uint64_t(index.base)>=children.size())
      fail("scalar_fold_invalid_index","sibling member index exceeds its members");
    const auto x=children[std::size_t(index.base)];
    return inUse({},[&]{return project(x,offset,desired);});
  }
  const auto [level,step]=*index.terms.begin();
  if(level>=domains.size() || !domains[level] || domains[level]>kMaxSiblingMembers)
    refuse("member binder outside its domain");
  const auto n=domains[level];
  std::vector<v::Value> values;values.reserve(n);
  for(std::uint64_t t=0;t<n;++t) {
    const auto p=__int128(index.base)+__int128(step)*t;
    if(p<0 || p>=__int128(children.size()))fail("scalar_fold_invalid_index","sibling member index exceeds its members");
    values.push_back(children[std::size_t(p)]);
  }
  const bool same=std::all_of(values.begin()+1,values.end(),[&](const v::Value& x){return x==values.front();});
  if(same || index.base!=0 || step!=1 || n!=children.size())return projectSiblingColumn(values,level,offset,desired);
  const auto& first=values.front();
  const auto cta=input.instanceOrigin(first).cta;
  for(const auto& x:values)if(input.instanceOrigin(x).cta!=cta)refuse("members in different CTAs");
  // A thread selection: each member's selected value, as a concrete instance selects it.
  if(std::any_of(values.begin(),values.end(),[](const v::Value& x){return bool(x.threadSelector());})) {
    std::vector<v::Value> chosen;chosen.reserve(n);
    for(const auto& x:values)chosen.push_back(input.canonicalInterpretation(inUse({},[&]{return resolveThreadSelector(x);})));
    return projectSiblingColumn(chosen,level,offset,desired);
  }
  for(const auto& x:values)
    if(bool(x.pointer())!=bool(first.pointer()) ||
       (x.pointer() && pointerLabel(*x.pointer())!=pointerLabel(*first.pointer())))refuse("members differ in pointer annotations");
  if(first.conversion()) {
    if(!first.indices().empty())refuse("component after a conversion");
    auto [entry,inserted]=sibling_operand_uses.try_emplace(use.get());
    if(inserted) {
      std::vector<v::Value> sources;sources.reserve(n);
      for(const auto& x:values) {
        if(!x.conversion() || !x.indices().empty() ||
           !(x.conversion()->spec==first.conversion()->spec || *x.conversion()->spec==*first.conversion()->spec))
          refuse("members differ in conversions");
        sources.push_back(input.canonicalInterpretation(x.conversion()->source));
      }
      const bool one=std::all_of(sources.begin()+1,sources.end(),[&](const v::Value& x){return x==sources.front();});
      entry->second=std::make_shared<IndexedSourceUse>(IndexedSourceUse{first,IndexedSourceUse::Kind::Conversion,{},
          {one?siblingExactUse(sources.front()):siblingUse(sources)}});
    }
    return inUse(entry->second,[&]{return projectImpl(first,offset,desired);});
  }
  if(!first.indices().empty()) {
    // The same constant component of every member's matrix.
    std::optional<std::int64_t> element;
    std::vector<v::Value> bases;bases.reserve(n);
    for(const auto& x:values) {
      if(x.conversion() || x.indices().size()!=first.indices().size())refuse("members differ in components");
      auto base=x.withoutSelection();
      const auto& shape=input.type(base).shape();
      if(shape.size()!=x.indices().size())fail("scalar_fold_component_rank","component index rank mismatch");
      std::int64_t flat=0;
      for(std::size_t j=0;j<shape.size();++j) {
        const auto k=inUse({},[&]{return known(x.indices()[j]);});
        if(!k || *k<0 || std::uint64_t(*k)>=shape[j])
          fail("scalar_fold_component_index","component index is not a fixed valid coordinate");
        flat=flat*std::int64_t(shape[j])+*k;
      }
      if(element && *element!=flat)refuse("members read different components");
      element=flat;
      bases.push_back(input.canonicalInterpretation(base));
    }
    for(const auto& b:bases)if(input.type(b)!=input.type(bases.front()))refuse("members differ in matrix types");
    const auto bytes=input.type(first).element().width()/8;
    if(!bytes || input.type(first).element().width()%8)fail("scalar_fold_subbyte_value","component payload must be byte aligned");
    return projectSiblingColumn(bases,level,plus(Offset(*element*std::int64_t(bytes)),offset),desired);
  }
  const auto& op=input.definingNode(first).operation();
  const auto& type=input.type(first);
  const auto signature=v::operationAttributes(op);
  for(const auto& x:values) {
    const auto& o=input.definingNode(x).operation();
    if(typeid(o)!=typeid(op) || o.name()!=op.name() || x.resultIndex()!=first.resultIndex() ||
       !(input.type(x)==type) || x.conversion() || !x.indices().empty() || v::operationAttributes(o)!=signature)
      refuse("members run different operations");
  }
  if(const auto* constant=dynamic_cast<const v::ConstantOp*>(&op)) {
    for(const auto& x:values) {
      const auto& c=dynamic_cast<const v::ConstantOp&>(input.definingNode(x).operation());
      if(c.literal()!=constant->literal() || bool(c.pointer())!=bool(constant->pointer()) ||
         (c.pointer() && pointerLabel(*c.pointer())!=pointerLabel(*constant->pointer())))
        refuse("members hold different literals");
    }
    return inUse({},[&]{return project(first,offset,desired);});
  }
  if(const auto* parameter=dynamic_cast<const v::InputParameterOp*>(&op)) {
    for(const auto& x:values) {
      const auto& p=dynamic_cast<const v::InputParameterOp&>(input.definingNode(x).operation());
      if(p.symbol()!=parameter->symbol() || p.specializedLiteral()!=parameter->specializedLiteral() ||
         bool(p.pointer())!=bool(parameter->pointer()) ||
         (p.pointer() && pointerLabel(*p.pointer())!=pointerLabel(*parameter->pointer())))
        refuse("members read different parameters");
    }
    return inUse({},[&]{return project(first,offset,desired);});
  }
  if(const auto* coordinate=dynamic_cast<const v::CoordinateOp*>(&op)) {
    std::vector<std::int64_t> coordinates;coordinates.reserve(n);
    for(const auto& x:values) {
      const auto& c=dynamic_cast<const v::CoordinateOp&>(input.definingNode(x).operation());
      if(c.kind()!=coordinate->kind() || c.axis()!=coordinate->axis())refuse("members read different coordinates");
      const auto bound=input.instanceOrigin(x).coordinate_value;
      if(!bound || *bound>std::uint64_t(INT64_MAX))fail("scalar_fold_coordinate","execution coordinate is not bound");
      coordinates.push_back(std::int64_t(*bound));
    }
    if(std::all_of(coordinates.begin(),coordinates.end(),[&](std::int64_t c){return c==coordinates.front();}))
      return inUse({},[&]{return project(first,offset,desired);});
    if(liftedCoordinate(op))liftRefuse("sibling members with different lifted coordinates");
    if(bounds(offset)!=std::pair<std::int64_t,std::int64_t>{0,0} || desired.width()!=type.element().width())
      fail("scalar_fold_invalid_index","coordinate projection requires the full scalar");
    const auto fitted=siblingInteger(coordinates,level);
    if(!fitted)refuse("member coordinates are not affine in the member (nor in the member xor a constant)");
    return result.graph.convert(offsetValue(*fitted),desired.toString(),"Convert");
  }
  if(dynamic_cast<const v::LoadOp*>(&op)) {
    const auto [lo,hi]=bounds(offset);
    if(lo!=hi || lo<0 || !desired.width() || desired.width()%8)refuse("member read slice is not a constant whole-byte slice");
    return *siblingLoad(values,level,std::uint64_t(lo),desired.width()/8,desired,false);
  }
  if(dynamic_cast<const v::WarpMmaOp*>(&op)) {
    // A warp MMA's 16x8 product: every member runs the same signature (checked above: type,
    // name and attributes, which spell m16n8kK and the element types), so its fragment layout is
    // the same in every member and only the operands differ. One fixed f32/s32 element of it is
    // the same product over each member's own operands (warpMma with `members`).
    const auto [lo,hi]=bounds(offset);
    const auto width=type.element().width()/8;
    if(lo!=hi || lo<0 || !width || lo%std::int64_t(width) || !(desired==type.element()) ||
       std::uint64_t(lo)/width>=type.bitSize()/type.element().width())
      refuse("warp MMA read is not one whole element of the product");
    for(const auto& x:values)
      if(input.instanceOperands(x).size()!=320)refuse("members differ in operand counts");
    const auto operands=siblingOperands(use.get(),values);
    return inUse(operands,[&]{return warpMma(first,Offset(lo/std::int64_t(width)),operands.get());});
  }
  if(!scalarOperation(op) || dynamic_cast<const v::ThreadForwardOp*>(&op) || laneRoot(first,type.element()))
    refuse("operation "+std::string(op.name())+" is not projected per member");
  const auto operands=siblingOperands(use.get(),values);
  return inUse(operands,[&]{return projectImpl(first,offset,desired);});
}

// The members' operand lists (values: one Value per member, the same operation) as one Operands
// use, memoized per sibling-member use: child k is the column of the members' operand k, exact
// when the members hold one Value there, else a sibling-member use. A literal operand (read by
// projection rules from the first member) must be that literal in every member; such a column is
// then the first member's literal, exactly. O(members x operands) once per use.
inline auto ScalarFoldLowering::siblingOperands(const IndexedSourceUse* use,const std::vector<v::Value>& values)
    -> std::shared_ptr<const IndexedSourceUse> {
  if(const auto found=sibling_operand_uses.find(use);found!=sibling_operand_uses.end())return found->second;
  const auto refuse=[&](const std::string& why){fail("compact_view_unsupported","sibling member read: "+why);};
  const auto& first=values.front();
  const auto operands=input.instanceOperands(first);
  std::vector<std::vector<v::Value>> columns(operands.size());
  for(const auto& x:values) {
    const auto own=input.instanceOperands(x);
    if(own.size()!=operands.size())refuse("members differ in operand counts");
    for(std::size_t k=0;k<own.size();++k)columns[k].push_back(input.canonicalInterpretation(own[k]));
  }
  std::vector<std::shared_ptr<const IndexedSourceUse>> uses;uses.reserve(columns.size());
  for(auto& column:columns) {
    const auto& head=column.front();
    bool one=std::all_of(column.begin()+1,column.end(),[&](const v::Value& x){return x==head;});
    if(!one && head.isBare())
      if(const auto* literal=dynamic_cast<const v::ConstantOp*>(&input.definingNode(head).operation())) {
        for(const auto& x:column) {
          const auto* c=dynamic_cast<const v::ConstantOp*>(&input.definingNode(x).operation());
          if(!c || !x.isBare() || x.pointer() || head.pointer() ||
             c->literal()!=literal->literal() || !(input.type(x)==input.type(head)))
            refuse("members hold different literal operands");
        }
        one=true;
      }
    uses.push_back(one?siblingExactUse(head):siblingUse(column));
  }
  return sibling_operand_uses.emplace(use,std::make_shared<IndexedSourceUse>(IndexedSourceUse{first,
      IndexedSourceUse::Kind::Operands,{},std::move(uses)})).first->second;
}

} // namespace
} // namespace sentryward::value_analysis
