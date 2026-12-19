#include "sentryward/scalar_fold/consolidate_outputs.h"
#include "sentryward/support/hash.h"
#include "sentryward/scalar_fold/u64_affine.h"
#include <algorithm>
#include <charconv>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>

namespace sentryward::scalar_fold {
namespace {
// Operand edges (and roots) addOuterBinder found binder-free and kept in place, per analysis thread.
thread_local std::size_t outer_binder_shared_operands=0;
// Row partners tensorizeRows skipped (progressesAt) without building shifted copies, per analysis thread.
thread_local std::size_t skipped_row_partners=0;
using Affine=U64Affine;
struct Forms : std::vector<std::optional<Affine>> {
  std::vector<bool> depends_on_output;
  // Nodes with no Index and no Fold at or below them (binder-free): addOuterBinder maps each such
  // node to itself (rebuilding it interns the identical node), so it neither visits nor rebuilds them.
  std::vector<bool> binder_free;
  // ShapeSignatures' memo (signature per node, and whether it is computed). A signature depends
  // only on the immutable node, its descendants and their affine forms, which extendForms never
  // changes once computed; so the memo is valid for as long as these forms are (one graph epoch,
  // across the merges of one MergeForms) and gives the values a fresh computation gives.
  std::vector<std::size_t> shape_memo;
  std::vector<char> shape_done;
};
struct PairHash {
  std::size_t operator()(const std::pair<Id,Id>& pair) const {
    return std::hash<Id>{}(pair.first) ^ (std::hash<Id>{}(pair.second)+0x9e3779b9+(pair.first<<6)+(pair.first>>2));
  }
};
// A map from node pairs to node IDs (a set when the value is unused): open addressing, linear
// probing, load at most 1/2, one array. Membership and values are those of an
// unordered_map<pair<Id,Id>,Id> with the same insertions; only nothing is allocated per entry.
// Node IDs are below SIZE_MAX, which marks an empty slot.
class PairTable {
 public:
  explicit PairTable(std::size_t expected=0) {
    std::size_t capacity=64;while(capacity<2*expected)capacity*=2;
    slots_.assign(capacity,Slot{});
  }
  const Id* find(Id a,Id b) const {
    const auto mask=slots_.size()-1;
    for(auto i=hash(a,b)&mask;;i=(i+1)&mask) {
      const auto& slot=slots_[i];
      if(slot.a==kEmpty)return nullptr;
      if(slot.a==a && slot.b==b)return &slot.value;
    }
  }
  bool contains(Id a,Id b) const {return find(a,b)!=nullptr;}
  // Inserts (a, b) -> value unless (a, b) is present; returns whether it inserted.
  bool emplace(Id a,Id b,Id value=0) {
    if(2*(size_+1)>slots_.size())grow();
    const auto mask=slots_.size()-1;
    for(auto i=hash(a,b)&mask;;i=(i+1)&mask) {
      auto& slot=slots_[i];
      if(slot.a==kEmpty){slot={a,b,value};++size_;return true;}
      if(slot.a==a && slot.b==b)return false;
    }
  }
  std::size_t size() const {return size_;}
 private:
  static constexpr Id kEmpty=std::numeric_limits<Id>::max();
  struct Slot {Id a=kEmpty,b=0,value=0;};
  static std::size_t hash(Id a,Id b) {
    std::uint64_t h=a*0x9e3779b97f4a7c15ULL^(b+0x632be59bd9b4e019ULL+(a<<6)+(a>>2));
    h^=h>>29;h*=0xbf58476d1ce4e5b9ULL;h^=h>>32;
    return static_cast<std::size_t>(h);
  }
  void grow() {
    std::vector<Slot> old;old.swap(slots_);
    slots_.assign(2*old.size(),Slot{});
    const auto mask=slots_.size()-1;
    for(const auto& slot:old)if(slot.a!=kEmpty)
      for(auto i=hash(slot.a,slot.b)&mask;;i=(i+1)&mask)
        if(slots_[i].a==kEmpty){slots_[i]=slot;break;}
  }
  std::vector<Slot> slots_;
  std::size_t size_=0;
};
bool plain(const Ref& ref) {return ref.conversion.empty() && ref.pointer_provenance.empty();}
void extendForms(const Graph& graph,Forms& result) {
  const auto begin=result.size();
  result.resize(graph.size());
  result.depends_on_output.resize(graph.size());
  result.binder_free.resize(graph.size());
  for(Id id=begin;id<graph.size();++id) {
    const auto& n=graph.node(id);
    bool depends=n.kind==Kind::Index && n.index_level==0;
    bool binder_free=n.kind!=Kind::Index && n.kind!=Kind::Fold;
    for(const auto& operand:n.operands) {
      depends=depends || result.depends_on_output[operand.node];
      binder_free=binder_free && result.binder_free[operand.node];
    }
    result.depends_on_output[id]=depends;
    result.binder_free[id]=binder_free;
    if(n.type!="u64" || !n.attributes.empty())continue;
    if(n.kind==Kind::Index){result[id]=Affine{0,{{n.index_level,1}}};continue;}
    if(n.kind==Kind::Constant) {
      std::uint64_t value=0;auto parsed=std::from_chars(n.name.data(),n.name.data()+n.name.size(),value);
      if(parsed.ec==std::errc{} && parsed.ptr==n.name.data()+n.name.size())result[id]=Affine{value,{}};
      continue;
    }
    if(n.kind!=Kind::Operation || n.operands.size()!=2 || !plain(n.operands[0]) || !plain(n.operands[1]))continue;
    const auto& a=result[n.operands[0].node];const auto& b=result[n.operands[1].node];if(!a || !b)continue;
    auto combined=combineAffine(n.name,*a,*b);if(!combined)continue;
    result[id]=std::move(combined);
  }
}
bool shifted(const Graph& graph,Ref first,Ref next,std::uint64_t shift,
             const Forms& affine,bool singleton) {
  // Read-only: the pairs point into first, next and graph storage, which stays put.
  std::vector<std::pair<const Ref*,const Ref*>> work{{&first,&next}};
  PairTable seen;
  while(!work.empty()) {
    const auto [px,py]=work.back();work.pop_back();
    const Ref& x=*px;const Ref& y=*py;
    if(!sameAnnotations(x,y))return false;
    if(x.node==y.node && !affine.depends_on_output[x.node])continue;
    if(!seen.emplace(x.node,y.node))continue;
    const auto& a=affine[x.node];const auto& b=affine[y.node];
    if(a && b) {
      // The coefficient maps compared without copies (without axis 0 for a singleton).
      const auto skip=[&](const auto& map){auto it=map.begin();if(singleton && it!=map.end() && it->first==0)++it;return it;};
      if(!std::equal(skip(a->coefficients),a->coefficients.end(),skip(b->coefficients),b->coefficients.end()))return false;
      auto found=a->coefficients.find(0);auto c=found==a->coefficients.end()?0:found->second;
      if(a->constant+c*shift!=b->constant)return false;
      continue;
    }
    const auto& p=graph.node(x);const auto& q=graph.node(y);
    if(!sameHeader(p,q))return false;
    for(std::size_t i=0;i<p.operands.size();++i)work.emplace_back(&p.operands[i],&q.operands[i]);
  }
  return true;
}
std::optional<Ref> generalizeSingletons(Graph& graph,Ref first,Ref next,
                                      const Forms& affine) {
  // The generalized node of each visited (first, next) node pair: its decorations are always
  // those of the visiting edge (decorated), and every such node is of this graph's epoch (no
  // collection runs here), so the node ID is kept. One flat table, nothing allocated per pair.
  PairTable result;
  const auto handle=[&](Id id){return graph.ref(id);};
  std::vector<std::pair<Ref,Ref>> work{{first,next}};
  auto decorated=[](Ref value,const Ref& source){
    value.conversion=source.conversion;value.converted_type=source.converted_type;
    value.pointer_provenance=source.pointer_provenance;return value;
  };
  while(!work.empty()) {
    const auto& top=work.back();
    if(!sameAnnotations(top.first,top.second))return std::nullopt;
    const Id xn=top.first.node,yn=top.second.node;
    if(result.contains(xn,yn)){work.pop_back();continue;}
    if(xn==yn && !affine.depends_on_output[xn]) {
      result.emplace(xn,yn,xn);work.pop_back();continue;
    }
    const auto& a=affine[xn];const auto& b=affine[yn];
    if(a && b) {
      // The two forms must agree outside axis 0; the generalized form is a's with axis 0 set to
      // the difference of the bases. Compared and read in place (the forms are not extended in
      // here, so a and b stay valid while nodes are interned): the terms are interned in the
      // order of the coefficient map with that entry, axis 0 first.
      work.pop_back();
      const auto skip=[](const auto& map){auto it=map.begin();if(it!=map.end() && it->first==0)++it;return it;};
      if(!std::equal(skip(a->coefficients),a->coefficients.end(),skip(b->coefficients),b->coefficients.end()))return std::nullopt;
      const auto base=a->constant,shift=b->constant-a->constant;
      auto value=graph.constant("u64",std::to_string(base));
      const auto add=[&](std::uint32_t axis,std::uint64_t c) {
        auto term=graph.index(axis);
        if(c!=1)term=graph.operation("Multiply","u64",{term,graph.constant("u64",std::to_string(c))});
        value=graph.operation("Add","u64",{value,term});
      };
      if(shift)add(0,shift);
      for(auto it=skip(a->coefficients);it!=a->coefficients.end();++it)if(it->second)add(it->first,it->second);
      result.emplace(xn,yn,value.node);continue;
    }
    // Shape and readiness from graph storage; nothing is interned until the node is ready.
    bool ready=true;
    {
      const auto& p=graph.node(xn);const auto& q=graph.node(yn);
      if(!sameHeader(p,q))return std::nullopt;
      for(std::size_t i=0;i<p.operands.size();++i) {
        const auto& left=p.operands[i];const auto& right=q.operands[i];
        if(!sameAnnotations(left,right))return std::nullopt;
        if(!result.contains(left.node,right.node)) {
          if(ready)ready=false;
          // work may reallocate: p and q stay valid (graph storage), top is not read again.
          work.emplace_back(left,right);
        }
      }
    }
    if(!ready)continue;
    work.pop_back();
    // The generalized operands read in place, then stable copies of the first node's fields
    // (interning below may move graph storage; nothing is interned before it).
    std::vector<Ref> operands;
    Node p;
    {
      const auto& first_node=graph.node(xn);const auto& q=graph.node(yn);
      operands.reserve(first_node.operands.size());
      for(std::size_t i=0;i<first_node.operands.size();++i)
        operands.push_back(decorated(handle(*result.find(first_node.operands[i].node,q.operands[i].node)),first_node.operands[i]));
      p.kind=first_node.kind;p.type=first_node.type;p.name=first_node.name;p.attributes=first_node.attributes;
      p.fold=first_node.fold;p.index_level=first_node.index_level;
    }
    Ref value;
    switch(p.kind) {
      case Kind::Constant:value=graph.constant(p.type,p.name);break;
      case Kind::InputParameter:value=graph.inputParameter(p.type,p.name);break;
      case Kind::Index:value=graph.index(p.index_level);break;
      case Kind::InputValue:value=graph.inputValue(p.name,operands.at(0),p.type);break;
      case Kind::Operation:
        value=graph.operation(p.name,p.type,std::move(operands),p.attributes);
        graph.markInstruction(value,instruction_mode::common(graph.instructionModes(xn),graph.instructionModes(yn)));
        break;
      case Kind::Fold:value=graph.fold(p.fold->reducer,operands.at(0),operands.at(1),
        p.fold->binder_level,p.fold->count,p.type);break;
    }
    result.emplace(xn,yn,value.node);
  }
  return decorated(handle(*result.find(first.node,next.node)),first);
}
bool flat(const OutputFamily& family) {
  return family.element_bytes && family.shape.size()==1 && family.shape[0] &&
    family.strides_bytes==std::vector<std::uint64_t>{family.element_bytes} &&
    family.shape[0]<=UINT64_MAX/family.element_bytes &&
    family.shape[0]*family.element_bytes<=UINT64_MAX-family.offset;
}
std::optional<std::uint64_t> scalarBytes(const std::string& type) {
  if(type=="bf16")return 2;
  if(type.size()<2 || (type[0]!='b' && type[0]!='u' && type[0]!='s' && type[0]!='f'))return {};
  unsigned bits=0;
  auto parsed=std::from_chars(type.data()+1,type.data()+type.size(),bits);
  if(parsed.ec!=std::errc{} || parsed.ptr!=type.data()+type.size() || !bits || bits%8 || bits>64)return {};
  return bits/8;
}
// affine covers the whole graph (extendForms); its depends_on_output marks the nodes that depend
// on the output index (an Index of level 0 below them).
void recoverCells(const Graph& graph,std::vector<OutputFamily>& families,const Forms& affine) {
  const auto& depends=affine.depends_on_output;
  for(auto& family:families) {
    if(!flat(family) || !plain(family.body) || !family.body.converted_type.empty())continue;
    const auto& node=graph.node(family.body);
    if(node.kind!=Kind::Operation || node.name!="ExtractBits" || node.operands.size()!=2 ||
       node.attributes!="width="+std::to_string(8*family.element_bytes) ||
       scalarBytes(node.type)!=family.element_bytes || !plain(node.operands[1]))continue;
    const auto source=node.operands[0];
    const auto bytes=scalarBytes(graph.type(source));
    if(!bytes || *bytes!=family.shape[0]*family.element_bytes || depends[source.node])continue;
    const auto& offset=affine[node.operands[1].node];
    if(!offset || offset->constant || offset->coefficients!=std::map<std::uint32_t,std::uint64_t>{{0,8*family.element_bytes}})continue;
    family.element_bytes=*bytes;family.shape={1};family.strides_bytes={*bytes};family.body=source;
  }
}
// The body over one more outer binder: every Index level and Fold binder level is one higher.
// A binder-free node (Forms::binder_free) is its own image: its operands are, by induction, their
// own images, and interning a node equal to an existing one returns that node (the graph is
// hash-consed, and its constructors store their arguments as given), while marking it with its
// own instruction modes adds nothing. So such a node and its subtree are neither visited nor
// rebuilt; the nodes interned, their IDs and their order are those of a full rebuild, which made
// no node for them. `mapped` (shared by the calls of one merge) holds only the rebuilt nodes.
// O(rebuilt nodes) instead of O(body). Nodes made after the forms were last extended count as
// not binder-free (rebuilt).
Ref addOuterBinder(Graph& graph,Ref root,std::map<Id,Ref>& mapped,const Forms& affine) {
  const auto unchanged=[&](Id id){return id<affine.binder_free.size() && affine.binder_free[id];};
  const auto use=[&](const Ref& old) {
    auto result=unchanged(old.node)?graph.ref(old.node):mapped.at(old.node);result.conversion=old.conversion;
    result.converted_type=old.converted_type;result.pointer_provenance=old.pointer_provenance;return result;
  };
  if(unchanged(root.node)){++outer_binder_shared_operands;return use(root);}
  std::vector<std::pair<Id,bool>> work{{root.node,false}};
  while(!work.empty()) {
    auto [id,ready]=work.back();work.pop_back();if(mapped.contains(id))continue;
    if(!ready) {
      // Read in place: nothing is interned before this node is ready.
      work.emplace_back(id,true);
      for(const auto& arg:graph.node(id).operands) {
        if(unchanged(arg.node)){++outer_binder_shared_operands;continue;}
        if(!mapped.contains(arg.node))work.emplace_back(arg.node,false);
      }
      continue;
    }
    // A stable copy: interning below may move graph storage.
    const auto node=graph.node(id);
    std::vector<Ref> args;args.reserve(node.operands.size());for(const auto& arg:node.operands)args.push_back(use(arg));
    Ref value;
    const auto level=[](std::uint32_t old) {
      if(old==UINT32_MAX)throw std::invalid_argument("output_binder_overflow");return old+1;
    };
    switch(node.kind) {
      case Kind::Constant:value=graph.constant(node.type,node.name);break;
      case Kind::InputParameter:value=graph.inputParameter(node.type,node.name);break;
      case Kind::InputValue:value=graph.inputValue(node.name,args.at(0),node.type);break;
      case Kind::Index:value=graph.index(level(node.index_level));break;
      case Kind::Operation:
        value=graph.operation(node.name,node.type,std::move(args),node.attributes);
        graph.markInstruction(value,graph.instructionModes(id));
        break;
      case Kind::Fold:value=graph.fold(node.fold->reducer,args.at(0),args.at(1),level(node.fold->binder_level),node.fold->count,node.type);break;
    }
    mapped.emplace(id,value);
  }
  return use(root);
}
// Class mode's member families (mergeRepresentativeFamilies): contiguous rows only.
std::vector<OutputFamily> tensorizeContiguous(Graph& graph,const std::vector<OutputFamily>& families,
                                  Forms& affine) {
  std::vector<OutputFamily> result;std::map<Id,Ref> shifted_roots;
  for(std::size_t i=0;i<families.size();) {
    const auto& first=families[i];
    auto end=i+1;
    if(flat(first) && first.shape[0]>1)while(end<families.size()) {
      const auto& next=families[end];
      const auto offset=static_cast<__int128>(first.offset)+static_cast<__int128>(end-i)*first.shape[0]*first.element_bytes;
      if(!flat(next) || next.allocation!=first.allocation || next.shape!=first.shape ||
         next.element_bytes!=first.element_bytes || offset!=next.offset)break;
      ++end;
    }
    if(end-i>1) {
      auto a=addOuterBinder(graph,first.body,shifted_roots,affine);
      auto b=addOuterBinder(graph,families[i+1].body,shifted_roots,affine);
      extendForms(graph,affine);
      if(auto generalized=generalizeSingletons(graph,a,b,affine)) {
        extendForms(graph,affine);std::size_t count=2;
        while(i+count<end) {
          auto next=addOuterBinder(graph,families[i+count].body,shifted_roots,affine);
          extendForms(graph,affine);
          if(!shifted(graph,*generalized,next,count,affine,true))break;
          ++count;
        }
        auto combined=first;combined.shape={count,first.shape[0]};
        combined.strides_bytes={first.shape[0]*first.element_bytes,first.element_bytes};
        combined.body=*generalized;graph.validateRoots(std::span(&combined.body,1),2);
        result.push_back(std::move(combined));i+=count;continue;
      }
    }
    result.push_back(first);++i;
  }
  return result;
}
// Rows of one output tensor: flat families of one shape whose bodies are one body over an outer
// row binder (generalizeSingletons on the first two, then `shifted` checks every further row
// exactly). The row stride is the distance to a partner row: the adjacent family when rows are
// contiguous, or a later one when other families (another CTA's rows of a [row, head, column]
// tensor) interleave. The first kTensorPartners candidate partners are tried and the longest run
// is kept. Every member is checked against the generalized body; nothing is extrapolated.
// O(F log F) lookups plus O(DAG) per tried partner and per member for F families.
constexpr std::size_t kTensorPartners=4;
// A run is kept only from this many rows on: it then replaces at least this many families (the
// per-family work of the comparison); shorter runs keep their row families.
constexpr std::size_t kTensorMinRows=16;
// Shape signatures of family bodies: equal signatures are necessary for generalizeSingletons on two
// bodies (addOuterBinder shifts every level of both alike). A node hashes its kind, type, name,
// attributes, fold and index level and its operand edges (node signature and decorations), except
// that an affine u64 node hashes only its coefficients: its base is what generalization varies.
// Unequal signatures skip a partner without building its shifted copy; equal ones are still
// generalized and checked exactly, so a hash collision only costs that work. O(DAG) per new node,
// memoized in the forms (Forms::shape_memo): each node once per graph epoch, across the merges of
// one MergeForms. Empty strings (most use strings) take their hash without a call: the same values.
class ShapeSignatures {
  static void mix(std::size_t& h,std::size_t x){HashCombine64(h,x);}
  static std::size_t text(const std::string& value) {
    static const std::size_t empty=std::hash<std::string>{}(std::string());
    return value.empty()?empty:std::hash<std::string>{}(value);
  }
  static std::size_t edge(std::size_t node,const Ref& ref) {
    std::size_t h=node;
    mix(h,text(ref.conversion));mix(h,text(ref.converted_type));mix(h,text(ref.pointer_provenance));
    return h;
  }
 public:
  static std::size_t of(const Graph& graph,Forms& affine,const Ref& root) {
    auto& memo=affine.shape_memo;auto& done=affine.shape_done;
    if(memo.size()<graph.size()){memo.resize(graph.size());done.resize(graph.size());}
    if(done[root.node])return edge(memo[root.node],root);
    std::vector<std::pair<Id,bool>> work{{root.node,false}};
    while(!work.empty()) {
      const auto [id,ready]=work.back();work.pop_back();
      if(done[id])continue;
      const auto& n=graph.node(id);
      if(!ready) {
        work.emplace_back(id,true);
        if(!affine[id])for(const auto& operand:n.operands)if(!done[operand.node])work.emplace_back(operand.node,false);
        continue;
      }
      std::size_t h=std::size_t(n.kind)+1;
      if(const auto& form=affine[id]) {
        mix(h,0xa5a5);for(const auto& [level,c]:form->coefficients){mix(h,level);mix(h,c);}
      } else {
        mix(h,text(n.type));mix(h,text(n.name));mix(h,text(n.attributes));mix(h,n.index_level);
        if(n.fold){mix(h,std::size_t(n.fold->reducer));mix(h,n.fold->binder_level);mix(h,n.fold->count);}
        for(const auto& operand:n.operands)mix(h,edge(memo[operand.node],operand));
      }
      memo[id]=h;done[id]=1;
    }
    return edge(memo[root.node],root);
  }
};
// Node triples, for progressesAt: open addressing, linear probing, load at most 1/2 (as PairTable).
class TripleSet {
 public:
  TripleSet():slots_(64,Slot{}) {}
  // Inserts (a, b, c) unless present; returns whether it inserted.
  bool insert(Id a,Id b,Id c) {
    if(2*(size_+1)>slots_.size())grow();
    const auto mask=slots_.size()-1;
    for(auto i=hash(a,b,c)&mask;;i=(i+1)&mask) {
      auto& slot=slots_[i];
      if(slot.a==kEmpty){slot={a,b,c};++size_;return true;}
      if(slot.a==a && slot.b==b && slot.c==c)return false;
    }
  }
 private:
  static constexpr Id kEmpty=std::numeric_limits<Id>::max();
  struct Slot {Id a=kEmpty,b=0,c=0;};
  static std::size_t hash(Id a,Id b,Id c) {
    std::uint64_t h=a*0x9e3779b97f4a7c15ULL^(b+0x632be59bd9b4e019ULL+(a<<6)+(a>>2));
    h^=h>>29;h*=0xbf58476d1ce4e5b9ULL;h^=(c+0x94d049bb133111ebULL)*0xff51afd7ed558ccdULL;h^=h>>32;
    return static_cast<std::size_t>(h);
  }
  void grow() {
    std::vector<Slot> old;old.swap(slots_);
    slots_.assign(2*old.size(),Slot{});
    const auto mask=slots_.size()-1;
    for(const auto& slot:old)if(slot.a!=kEmpty)
      for(auto i=hash(slot.a,slot.b,slot.c)&mask;;i=(i+1)&mask)
        if(slots_[i].a==kEmpty){slots_[i]=slot;break;}
  }
  std::vector<Slot> slots_;
  std::size_t size_=0;
};
// A read-only necessary condition for one step of a row run in tensorizeRows: false only when
// generalizeSingletons(addOuterBinder(first), addOuterBinder(next)) fails, or when it succeeds with
// a body G and shifted(G, addOuterBinder(member), k, singleton) fails. It walks the unshifted bodies
// as node triples (p, q, r) of first, next and member, mirroring both walks on the shifted copies:
// - addOuterBinder raises every Index and Fold level by one and keeps every other field, so the
//   affine form of a shifted node is the node's form with every axis raised by one (no axis 0) and
//   the same base, and two shifted nodes are equal exactly when the unshifted ones are;
// - an edge's decorations must be equal on the three sides (both walks compare them; G's edges
//   carry first's decorations);
// - p == q: G's node is p's shifted copy, compared with r's by shifted: equal nodes pass, affine
//   ones need equal forms (no axis 0, so equal bases), others equal fields and operands (mirrored
//   exactly, as pairs (p, r));
// - p, q affine: generalization needs equal coefficient maps (no axis 0 after the shift), and G's
//   node is the form of p with axis 0 = q.constant - p.constant; shifted then needs an affine r to
//   have the same coefficients and the constant p.constant + (q.constant - p.constant) * k; a
//   non-affine r is not decided here (accepted);
// - otherwise generalization needs equal fields of p and q (kind, type, name, attributes, fold,
//   index level, operand count) and recurses into the operand pairs; for a non-affine r, G's node
//   (p's fields) against r's needs r's fields to equal p's (a non-affine r is never equal to G's
//   node or compared by forms) and recurses into the operand triples; an affine r is not decided
//   (only the generalization's own conditions below are checked).
// Every rejection is a condition one of the two walks requires, so a rejected step would fail;
// an accepted step is then built and checked by the two walks. O(distinct triples) with no
// interning, against O(both bodies) interned nodes for the shifted copies and the generalization.
bool progressesAt(const Graph& graph,const Forms& affine,const Ref& first,const Ref& next,const Ref& member,
                  std::uint64_t k) {
  // q == nullptr: the pair (p, r) of a shared node (p == q); r == nullptr: generalization only.
  struct Item {const Ref* p;const Ref* q;const Ref* r;};
  constexpr Id kNone=std::numeric_limits<Id>::max();
  std::vector<Item> work{{&first,&next,&member}};
  TripleSet seen;
  while(!work.empty()) {
    auto [pp,pq,pr]=work.back();work.pop_back();
    const Ref& p=*pp;
    if(pr && !sameAnnotations(p,*pr))return false;
    if(pq && !sameAnnotations(p,*pq))return false;
    if(pq && p.node==pq->node)pq=nullptr;
    if(!pq) {
      // shifted on the shifted copies of p and r.
      if(!pr || p.node==pr->node)continue;
      if(!seen.insert(p.node,kNone,pr->node))continue;
      const auto& fp=affine[p.node];const auto& fr=affine[pr->node];
      if(fp && fr) {
        if(fp->coefficients!=fr->coefficients || fp->constant!=fr->constant)return false;
        continue;
      }
      const auto& np=graph.node(p.node);const auto& nr=graph.node(pr->node);
      if(!sameHeader(np,nr))return false;
      for(std::size_t i=0;i<np.operands.size();++i)work.push_back({&np.operands[i],nullptr,&nr.operands[i]});
      continue;
    }
    const Ref& q=*pq;
    if(!seen.insert(p.node,q.node,pr?pr->node:kNone))continue;
    const auto& fp=affine[p.node];const auto& fq=affine[q.node];
    if(fp && fq) {
      if(fp->coefficients!=fq->coefficients)return false;
      if(pr)if(const auto& fr=affine[pr->node])
        if(fr->coefficients!=fp->coefficients || fr->constant!=fp->constant+(fq->constant-fp->constant)*k)return false;
      continue;
    }
    const auto& np=graph.node(p.node);const auto& nq=graph.node(q.node);
    if(!sameHeader(np,nq))return false;
    const Node* nr=nullptr;
    if(pr && !affine[pr->node]) {
      nr=&graph.node(pr->node);
      if(!sameHeader(np,*nr))return false;
    }
    for(std::size_t i=0;i<np.operands.size();++i)
      work.push_back({&np.operands[i],&nq.operands[i],nr?&nr->operands[i]:nullptr});
  }
  return true;
}
std::vector<OutputFamily> tensorizeRows(Graph& graph,const std::vector<OutputFamily>& families,
                                  Forms& affine) {
  std::vector<OutputFamily> result;std::map<Id,Ref> shifted_roots;
  std::map<std::pair<std::string,std::uint64_t>,std::size_t> at;
  for(std::size_t i=0;i<families.size();++i)at.emplace(std::pair{families[i].allocation,families[i].offset},i);
  std::vector<bool> used(families.size());
  const auto row=[&](const OutputFamily& f){return static_cast<unsigned __int128>(f.shape[0])*f.element_bytes;};
  // An output at a symbolic position (kPlacementOperation) keeps its own family: its offset is
  // only the constant part of its position.
  const auto placed=[&](const OutputFamily& f) {
    const auto& node=graph.node(f.body);
    return node.kind==Kind::Operation && node.name==kPlacementOperation;
  };
  const auto sameRow=[&](const OutputFamily& f,const OutputFamily& first) {
    return flat(f) && !placed(f) && f.allocation==first.allocation && f.shape==first.shape &&
        f.element_bytes==first.element_bytes;
  };
  // Rows are merged only inside a regular tiling: a maximal range of consecutive families (in
  // (allocation, offset) order) that are all rows of one shape, so every family between two
  // members of a run (another tensor's interleaved row) has that shape too. A row cut into pieces
  // of different lengths (column ranges computed differently, such as chunk prefixes) keeps its
  // row families, whose per-row comparison those pieces need. O(F).
  ShapeSignatures shapes;  // stateless: the memo is in the forms
  std::vector<std::size_t> tile(families.size());
  for(std::size_t k=1;k<families.size();++k)
    tile[k]=tile[k-1]+!(flat(families[k-1]) && !placed(families[k-1]) && sameRow(families[k],families[k-1]));
  for(std::size_t i=0;i<families.size();++i) {
    if(used[i])continue;
    const auto& first=families[i];
    std::vector<std::size_t> best{i};std::optional<Ref> best_body;std::uint64_t best_stride=0;
    if(flat(first) && !placed(first) && first.shape[0]>1) {
      std::size_t tried=0;
      for(auto j=i+1;j<families.size() && tried<kTensorPartners;++j) {
        const auto& next=families[j];
        if(next.allocation!=first.allocation || tile[j]!=tile[i])break;
        if(used[j] || !sameRow(next,first) || static_cast<unsigned __int128>(next.offset)<first.offset+row(first))continue;
        ++tried;
        const auto signature=shapes.of(graph,affine,first.body);
        if(signature!=shapes.of(graph,affine,next.body))continue;
        const auto stride=next.offset-first.offset;
        // A run is kept only from kTensorMinRows rows on, and each of its rows is an unused row of
        // this tiling with the first row's signature at first + k * stride: look the first
        // kTensorMinRows up before building any shifted copy. A partner that fails this can only
        // give a shorter run, which is not kept. O(kTensorMinRows log F).
        bool reaches=true;
        for(std::size_t k=2;k<kTensorMinRows && reaches;++k) {
          const auto offset=static_cast<unsigned __int128>(first.offset)+static_cast<unsigned __int128>(k)*stride;
          const auto found=offset>UINT64_MAX?at.end():at.find({first.allocation,static_cast<std::uint64_t>(offset)});
          reaches=found!=at.end() && !used[found->second] && tile[found->second]==tile[i] &&
              sameRow(families[found->second],first) && shapes.of(graph,affine,families[found->second].body)==signature;
        }
        if(!reaches)continue;
        // The run's third row (found above) must be the generalization of the first two at row 2;
        // a run that stops before it has fewer than kTensorMinRows rows and is not kept, so a
        // partner that progressesAt rejects is skipped before any shifted copy is built. An
        // accepted partner is built and checked in full. O(bodies) read-only.
        if(const auto third=at.find({first.allocation,first.offset+2*stride});
           !progressesAt(graph,affine,first.body,next.body,families[third->second].body,2)){++skipped_row_partners;continue;}
        auto a=addOuterBinder(graph,first.body,shifted_roots,affine);
        auto b=addOuterBinder(graph,next.body,shifted_roots,affine);
        extendForms(graph,affine);
        auto generalized=generalizeSingletons(graph,a,b,affine);
        if(!generalized)continue;
        extendForms(graph,affine);
        std::vector<std::size_t> members{i,j};
        for(;;) {
          const auto offset=static_cast<unsigned __int128>(first.offset)+static_cast<unsigned __int128>(members.size())*stride;
          if(offset>UINT64_MAX)break;
          const auto found=at.find({first.allocation,static_cast<std::uint64_t>(offset)});
          if(found==at.end() || used[found->second] || tile[found->second]!=tile[i] ||
             !sameRow(families[found->second],first))break;
          auto member=addOuterBinder(graph,families[found->second].body,shifted_roots,affine);
          extendForms(graph,affine);
          if(!shifted(graph,*generalized,member,members.size(),affine,true))break;
          members.push_back(found->second);
        }
        if(members.size()>best.size()){best=std::move(members);best_body=*generalized;best_stride=stride;}
      }
    }
    if(best.size()>=kTensorMinRows) {
      for(const auto k:best)used[k]=true;
      auto combined=first;combined.shape={best.size(),first.shape[0]};
      combined.strides_bytes={best_stride,first.element_bytes};
      combined.body=*best_body;graph.validateRoots(std::span(&combined.body,1),2);
      result.push_back(std::move(combined));continue;
    }
    used[i]=true;result.push_back(first);
  }
  return result;
}
// Runs of at least kTensorMinRows one-element families of one allocation and element width at one
// constant stride larger than the element become one one-dimensional family with that stride (one
// scalar per row of a [row, head] tensor whose other heads are stored elsewhere or computed
// differently). The first two members give the generalized body (generalizeSingletons); every
// further member is checked as that body at its index (shifted), so a member that differs ends
// the run. Families between the members are untouched; an output at a symbolic position keeps
// its own family. Partners: the next kTensorPartners one-element families of the allocation;
// equal shape signatures and the first kTensorMinRows offsets are looked up before any body is
// built. O(F log F) lookups, plus the bodies of the runs compared once per member.
std::vector<OutputFamily> stridedRuns(Graph& graph,const std::vector<OutputFamily>& families,Forms& affine) {
  std::vector<OutputFamily> result;
  std::map<std::pair<std::string,std::uint64_t>,std::size_t> at;
  for(std::size_t i=0;i<families.size();++i)at.emplace(std::pair{families[i].allocation,families[i].offset},i);
  std::vector<bool> used(families.size());
  const auto single=[&](const OutputFamily& f) {
    if(!flat(f) || f.shape[0]!=1)return false;
    const auto& node=graph.node(f.body);
    return !(node.kind==Kind::Operation && node.name==kPlacementOperation);
  };
  ShapeSignatures shapes;  // stateless: the memo is in the forms
  for(std::size_t i=0;i<families.size();++i) {
    if(used[i])continue;
    const auto& first=families[i];
    std::vector<std::size_t> best{i};std::optional<Ref> best_body;std::uint64_t best_stride=0;
    if(single(first)) {
      const auto signature=shapes.of(graph,affine,first.body);
      const auto member=[&](std::size_t k) {
        const auto& f=families[k];
        return !used[k] && single(f) && f.element_bytes==first.element_bytes &&
            shapes.of(graph,affine,f.body)==signature;
      };
      std::size_t tried=0;
      for(auto j=i+1;j<families.size() && tried<kTensorPartners;++j) {
        const auto& next=families[j];
        if(next.allocation!=first.allocation)break;
        if(used[j] || !single(next) || next.element_bytes!=first.element_bytes ||
           next.offset-first.offset<=first.element_bytes)continue;
        ++tried;
        if(!member(j))continue;
        const auto stride=next.offset-first.offset;
        const auto find=[&](std::size_t k) {
          const auto offset=static_cast<unsigned __int128>(first.offset)+static_cast<unsigned __int128>(k)*stride;
          return offset>UINT64_MAX?at.end():at.find({first.allocation,static_cast<std::uint64_t>(offset)});
        };
        bool reaches=true;
        for(std::size_t k=2;k<kTensorMinRows && reaches;++k) {
          const auto found=find(k);
          reaches=found!=at.end() && member(found->second);
        }
        if(!reaches)continue;
        auto generalized=generalizeSingletons(graph,first.body,next.body,affine);
        extendForms(graph,affine);
        if(!generalized)continue;
        std::vector<std::size_t> members{i,j};
        for(;;) {
          const auto found=find(members.size());
          if(found==at.end() || !member(found->second) ||
             !shifted(graph,*generalized,families[found->second].body,members.size(),affine,true))break;
          members.push_back(found->second);
        }
        if(members.size()>best.size()){best=std::move(members);best_body=*generalized;best_stride=stride;}
      }
    }
    if(best.size()>=kTensorMinRows) {
      for(const auto k:best)used[k]=true;
      auto combined=first;combined.shape={best.size()};combined.strides_bytes={best_stride};
      combined.body=*best_body;graph.validateRoots(std::span(&combined.body,1),1);
      result.push_back(std::move(combined));continue;
    }
    used[i]=true;result.push_back(first);
  }
  return result;
}
}
// Rows that continue an existing strided-row family: a one-dimensional family of the row length at
// the family's next row offset joins it when its body is the family's body at that row index
// (shifted, the check tensorizeRows makes for every member). tensorizeRows only builds a family
// from at least kTensorMinRows single rows; a lowering that merges its pending outputs again and
// again (class mode under node pressure) completes rows a few at a time, and without this each
// later row would stay a family of its own beside the family it continues. Families are in
// (allocation, offset) order, so a row follows its family. O(F log F) lookups, plus one shifted
// copy and one comparison per row tried; a row that differs ends the extension.
std::vector<OutputFamily> extendRowFamilies(Graph& graph,const std::vector<OutputFamily>& families,Forms& affine) {
  std::map<std::pair<std::string,std::uint64_t>,std::size_t> at;
  for(std::size_t i=0;i<families.size();++i)at.emplace(std::pair{families[i].allocation,families[i].offset},i);
  const auto placed=[&](const OutputFamily& f) {
    const auto& node=graph.node(f.body);
    return node.kind==Kind::Operation && node.name==kPlacementOperation;
  };
  std::vector<bool> used(families.size());
  std::map<Id,Ref> shifted_roots;
  std::vector<OutputFamily> result;
  for(std::size_t i=0;i<families.size();++i) {
    if(used[i])continue;
    used[i]=true;
    auto tensor=families[i];
    const bool rows=tensor.element_bytes && tensor.shape.size()==2 && tensor.strides_bytes.size()==2 &&
        tensor.strides_bytes[1]==tensor.element_bytes && tensor.shape[0] && tensor.shape[1]>1 && !placed(tensor);
    while(rows) {
      const auto offset=static_cast<unsigned __int128>(tensor.offset)+
          static_cast<unsigned __int128>(tensor.shape[0])*tensor.strides_bytes[0];
      if(offset>UINT64_MAX)break;
      const auto found=at.find({tensor.allocation,static_cast<std::uint64_t>(offset)});
      if(found==at.end() || used[found->second])break;
      const auto& row=families[found->second];
      if(!flat(row) || placed(row) || row.element_bytes!=tensor.element_bytes || row.shape[0]!=tensor.shape[1])break;
      const auto member=addOuterBinder(graph,row.body,shifted_roots,affine);
      extendForms(graph,affine);
      if(!shifted(graph,tensor.body,member,tensor.shape[0],affine,true))break;
      used[found->second]=true;++tensor.shape[0];
    }
    result.push_back(std::move(tensor));
  }
  return result;
}
std::size_t outerBinderSharedOperands() {return outer_binder_shared_operands;}
std::size_t skippedRowPartners() {return skipped_row_partners;}
struct MergeForms::Impl {
  Forms affine;
  std::uint64_t owner=0;
};
MergeForms::MergeForms():impl_(std::make_unique<Impl>()) {}
MergeForms::~MergeForms()=default;
std::size_t MergeForms::observed(const Graph& graph) {
  auto& cache=*impl_;
  const auto owner=graph.size()?graph.ref(0).owner:0;
  if(cache.affine.empty())return 0;
  if(cache.owner!=owner || cache.affine.size()>graph.size()){cache.affine=Forms{};cache.owner=0;return 0;}
  return cache.affine.size();
}
void MergeForms::remap(const Graph& graph,std::span<const std::optional<Id>> weak) {
  auto& cache=*impl_;auto& forms=cache.affine;
  const auto drop=[&]{forms=Forms{};cache.owner=0;};
  if(weak.size()!=forms.size())return drop();
  // Live order is kept, so the survivors of the observed nodes take the IDs 0, 1, ... in order:
  // each form moves down to its new ID (never above its old one), in place. Anything else drops
  // the forms (the next merge recomputes them).
  auto& memo=forms.shape_memo;auto& done=forms.shape_done;
  Id next=0;
  for(Id old=0;old<weak.size();++old) {
    if(!weak[old])continue;
    if(*weak[old]!=next || next>=graph.size())return drop();
    if(next!=old) {
      forms[next]=std::move(forms[old]);
      forms.depends_on_output[next]=forms.depends_on_output[old];
      forms.binder_free[next]=forms.binder_free[old];
      if(old<memo.size()){memo[next]=memo[old];done[next]=done[old];}
      else if(next<memo.size()){memo[next]=0;done[next]=0;}
    }
    ++next;
  }
  forms.resize(next);forms.depends_on_output.resize(next);forms.binder_free.resize(next);
  if(memo.size()>next){memo.resize(next);done.resize(next);}
  cache.owner=graph.size()?graph.ref(0).owner:0;
}
namespace {
// The affine forms of graph, kept from an earlier merge of this MergeForms on the same graph epoch
// (nodes are immutable and only appended until a collection renumbers them, which changes the
// owner or can shrink the graph); recomputed otherwise. extendForms adds the nodes made since.
Forms& formsOf(Graph& graph,MergeForms::Impl& cache) {
  const auto owner=graph.size()?graph.ref(0).owner:0;
  if(cache.owner!=owner || cache.affine.size()>graph.size()){cache.affine=Forms{};cache.owner=owner;}
  extendForms(graph,cache.affine);
  return cache.affine;
}
}
std::size_t mergeOutputFamilies(Graph& graph,std::vector<OutputFamily>& families,MergeOptions options) {
  MergeForms forms;
  return mergeOutputFamilies(graph,families,options,forms);
}
std::size_t mergeOutputFamilies(Graph& graph,std::vector<OutputFamily>& families,MergeOptions options,
                                MergeForms& forms) {
  auto& affine=formsOf(graph,*forms.impl_);
  const auto before=families.size();
  recoverCells(graph,families,affine);
  std::stable_sort(families.begin(),families.end(),[](const auto& a,const auto& b){
    return std::tie(a.allocation,a.offset)<std::tie(b.allocation,b.offset);
  });
  std::vector<OutputFamily> merged;
  for(const auto& family:families) {
    if(!merged.empty()) {
      auto& previous=merged.back();
      if(flat(previous) && flat(family) && previous.allocation==family.allocation &&
          previous.element_bytes==family.element_bytes &&
          previous.offset+previous.shape[0]*previous.element_bytes==family.offset) {
        bool matches=shifted(graph,previous.body,family.body,previous.shape[0],affine,family.shape[0]==1);
        if(!matches && previous.shape[0]==1 && family.shape[0]==1) {
          auto generalized=generalizeSingletons(graph,previous.body,family.body,affine);
          extendForms(graph,affine);
          if(generalized){previous.body=*generalized;matches=true;}
        }
        if(matches){previous.shape[0]+=family.shape[0];continue;}
      }
    }
    merged.push_back(family);
  }
  if(options.strided_runs)merged=stridedRuns(graph,merged,affine);
  if(options.strided_runs && options.strided_rows)merged=extendRowFamilies(graph,merged,affine);
  if(options.tensor_families)merged=tensorizeContiguous(graph,merged,affine);
  else if(options.strided_rows)merged=tensorizeRows(graph,merged,affine);
  families=std::move(merged);
  return before-families.size();
}
std::size_t consolidateOutputs(Artifact& artifact,MergeOptions options,
                               std::span<std::optional<Id>> weak_nodes,
                               const Graph::RemapObserver& observer) {
  auto& graph=artifact.graph;
  std::map<std::uint32_t,std::vector<Ref>> validation_roots;
  for(const auto& output:artifact.outputs)validation_roots[0].push_back(output.value);
  for(const auto& f:artifact.output_families)validation_roots[f.shape.size()].push_back(f.body);
  for(const auto& [depth,roots]:validation_roots)graph.validateRoots(roots,depth);
  const auto removed=mergeOutputFamilies(graph,artifact.output_families,options);
  std::vector<Ref> roots;
  for(const auto& output:artifact.outputs)roots.push_back(output.value);
  for(const auto& family:artifact.output_families)roots.push_back(family.body);
  graph.collect(roots,weak_nodes,observer);
  std::size_t i=0;
  for(auto& output:artifact.outputs)output.value=roots[i++];
  for(auto& family:artifact.output_families)family.body=roots[i++];
  return removed;
}
}
