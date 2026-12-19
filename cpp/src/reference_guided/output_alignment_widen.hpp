#pragma once
#include "output_alignment_geometry.hpp"
#include "sentryward/scalar_fold/output_family.h"
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>

// Narrow output families: families whose elements are narrower than the compared tensor element
// (a byte-granular TMA or bulk copy, a v2.b8 store of a two-byte element, the bytes of a computed
// word stored one at a time). widenNarrowFamilies regroups the bytes of each tensor element into
// one family of whole elements, only where the element's value is provably the concatenation of
// its bytes in little-endian order:
//  - byte lanes of one value: lane t is ExtractBits(V, 8e t) of one word V of the element's width;
//    the element is V;
//  - transport: lane t is a raw read InputValue(A, a_t) of e bytes with a_t = a_0 + e t (mod 2^64);
//    the element is the w-byte raw read InputValue(A, a_0);
//  - zero: every lane is the constant 0 (e.g. a zero-filled staging tile); the element is 0.
// The lanes are either e-byte families at offsets o + e t with equal shapes and strides (one
// element per family coordinate), or one family dimension of stride e whose extent is a multiple
// of k = w / e (coordinate i = k j + t). A family at a symbolic position (a placement root) is
// widened by its value (operand 0) the same way, keeping its placement: its atoms may not read the
// widened dimension, and lane families must share the placement. Everything else stays narrow and
// partition refuses it. Exact: each form states the stored bytes. Cost: O(families x lanes) affine-form
// evaluations of address/offset expressions (memoized per node and substitution), plus one O(nodes)
// pass over index-level usage when a byte-lane form is tried.
namespace rg::output_alignment_detail {
namespace widen_detail {
// An integer-valued expression c + sum coefficient x atom, exact over Z. Atoms: family coordinates
// (key -(level + 1)) and opaque edges (key >= 0). The value of a u64 expression is the form modulo
// 2^64; equal forms modulo 2^64 are equal addresses.
struct Form {Z constant=0;std::map<int64_t,Z> terms;};
inline bool parseIntegral(const std::string& s,Z& out) {
  try {const Q q=decimal(s);if(q.denominator()!=1)return false;out=q.numerator();return true;}
  catch(const std::exception&) {return false;}
}
inline bool wide(const std::string& t){return t=="u64" || t=="s64" || t=="b64";}
// The bit width of a scalar type name whose digits end it (b16, u8, s32, f16, bf16); 0 otherwise.
inline unsigned typeBits(const std::string& t) {
  std::size_t i=0;while(i<t.size() && !(t[i]>='0' && t[i]<='9'))++i;
  if(i==t.size() || t.size()-i>4)return 0;
  for(std::size_t j=i;j<t.size();++j)if(!(t[j]>='0' && t[j]<='9'))return 0;
  return unsigned(std::stoul(t.substr(i)));
}
// Bit identity of a w-bit unsigned/bit value through integer Bitcasts and zero-extending/truncating
// Converts that never drop below w bits and end at w bits (e.g. Convert(u8 -> u16); Convert(u16 -> u8)).
inline bool bitIdentity(const std::string& conversion,unsigned w) {
  if(conversion.empty())return true;
  static const std::regex part(R"(\s*(Bitcast|Convert)\s*\(\s*([bu])([0-9]+)\s*->\s*([bu])([0-9]+)\s*\)\s*)");
  std::stringstream stream(conversion);std::string piece;unsigned current=w;
  while(std::getline(stream,piece,';')) {
    std::smatch m;
    if(!std::regex_match(piece,m,part))return false;
    const unsigned from=unsigned(std::stoul(m[3])),to=unsigned(std::stoul(m[5]));
    if(from!=current || to<w || (m[1]=="Bitcast" && from!=to))return false;
    current=to;
  }
  return current==w;
}
// Affine forms of a document's u64 address expressions under one substitution of a family
// coordinate (level -> multiplier x level + addend); memoized per node.
class Forms {
 public:
  struct Substitution {unsigned level;uint64_t multiplier,addend;};
  // `dependent` (with a substitution): whether an expression reads the substituted coordinate. Such
  // an expression has no opaque form (its value changes with the substitution), so a form that
  // would need it is none.
  Forms(const Document& doc,std::vector<uint64_t> extents,std::optional<Substitution> sub,
        std::map<std::pair<Id,std::string>,int64_t>& opaque,std::function<bool(const Edge&)> dependent={})
      :doc_(doc),extents_(std::move(extents)),sub_(sub),opaque_(opaque),dependent_(std::move(dependent)) {}
  std::optional<Form> edge(const Edge& e,unsigned depth=0) {
    if(depth>64)return std::nullopt;
    if(!e.conversion.empty()) {
      static const std::regex bitcast(R"(\s*Bitcast\s*\(\s*[bsu]64\s*->\s*[bsu]64\s*\)\s*)");
      std::stringstream stream(e.conversion);std::string piece;bool same=true;
      while(same && std::getline(stream,piece,';'))same=std::regex_match(piece,bitcast);
      if(!same)return atom(e);
    }
    return node(e.node,depth);
  }
  // The exact integer range of a form whose atoms are all family coordinates, else none.
  std::optional<std::pair<Z,Z>> range(const Form& f) const {
    Z lo=f.constant,hi=f.constant;
    for(const auto& [key,c]:f.terms) {
      if(key>=0)return std::nullopt;
      const auto level=std::size_t(-key-1);
      if(level>=extents_.size() || !extents_[level])return std::nullopt;
      const Z top=Z(extents_[level]-1)*c;
      if(c>0)hi+=top;else lo+=top;
    }
    return std::pair{lo,hi};
  }
 private:
  std::optional<Form> atom(const Edge& e) {
    if(sub_ && dependent_ && dependent_(e))return std::nullopt;
    const auto key=std::pair{e.node,e.conversion};
    auto it=opaque_.find(key);
    if(it==opaque_.end())it=opaque_.emplace(key,int64_t(opaque_.size())).first;
    Form f;f.terms[it->second]=1;return f;
  }
  static Form scale(Form f,const Z& c) {
    if(c==0)return Form{};
    f.constant*=c;for(auto& [key,x]:f.terms)x*=c;return f;
  }
  static Form plus(Form a,const Form& b,const Z& sign) {
    a.constant+=sign*b.constant;
    for(const auto& [key,x]:b.terms){auto& y=a.terms[key];y+=sign*x;if(y==0)a.terms.erase(key);}
    return a;
  }
  std::optional<Form> node(Id id,unsigned depth) {
    if(auto it=memo_.find(id);it!=memo_.end())return it->second;
    const auto& n=doc_.nodes.at(id);
    std::optional<Form> result;
    if(n.kind=="Constant") {
      Z v;if(parseIntegral(n.name,v)){Form f;f.constant=v;result=f;}
      else result=atom(Edge(id));
    } else if(n.kind=="Index") {
      if(n.level>=extents_.size())result=std::nullopt; // a binder: the rules below do not apply
      else {
        Form f;
        if(sub_ && n.level==sub_->level) {
          if(sub_->multiplier)f.terms[-int64_t(n.level)-1]=Z(sub_->multiplier);
          f.constant=Z(sub_->addend);
        } else f.terms[-int64_t(n.level)-1]=1;
        result=f;
      }
    } else if(n.kind=="Operation" && n.attributes.empty() && wide(n.type) && n.operands.size()==2) {
      auto x=edge(n.operands[0],depth+1),y=edge(n.operands[1],depth+1);
      if(!x || !y)result=std::nullopt;
      else if(n.name=="Add")result=plus(*x,*y,1);
      else if(n.name=="Subtract")result=plus(*x,*y,-1);
      else if(n.name=="Multiply" && y->terms.empty())result=scale(*x,y->constant);
      else if(n.name=="Multiply" && x->terms.empty())result=scale(*y,x->constant);
      else if(n.name=="ShiftLeft" && y->terms.empty() && y->constant>=0 && y->constant<64)
        result=scale(*x,pow2(y->constant.convert_to<unsigned>()));
      else if((n.name=="Divide" || n.name=="Remainder") && n.type=="u64" && y->terms.empty() && y->constant>0) {
        // Unsigned floor division of q Y + c by q (Y an integer form, the whole value in [0, 2^64),
        // so it is the exact integer): Y + floor(c/q), remainder c mod q.
        const Z q=y->constant;const auto r=range(*x);
        bool divisible=r && r->first>=0 && r->second<pow2(64);
        for(const auto& [key,c]:x->terms)divisible=divisible && modz(c,q)==0;
        if(!divisible)result=atom(Edge(id));
        else if(n.name=="Divide") {
          Form f;f.constant=floorz(x->constant,q);
          for(const auto& [key,c]:x->terms)f.terms[key]=c/q;
          result=f;
        } else {Form f;f.constant=modz(x->constant,q);result=f;}
      } else result=atom(Edge(id));
    } else result=atom(Edge(id));
    memo_.emplace(id,result);
    return result;
  }
  const Document& doc_;
  std::vector<uint64_t> extents_;
  std::optional<Substitution> sub_;
  std::map<std::pair<Id,std::string>,int64_t>& opaque_;
  std::function<bool(const Edge&)> dependent_;
  std::unordered_map<Id,std::optional<Form>> memo_;
};
// (a - b) mod 2^64 == d, all coefficients cancelling modulo 2^64.
inline bool differsBy(const Form& a,const Form& b,const Z& d) {
  const Z m=pow2(64);
  if(modz(a.constant-b.constant-d,m)!=0)return false;
  std::map<int64_t,Z> diff=a.terms;
  for(const auto& [key,c]:b.terms)diff[key]-=c;
  for(const auto& [key,c]:diff)if(modz(c,m)!=0)return false;
  return true;
}
inline std::string edgeType(const Document& d,const Edge& e) {
  return e.converted_type.empty()?d.nodes.at(e.node).type:e.converted_type;
}
inline bool bitsType(const std::string& t){return t.size()>1 && (t[0]=='b' || t[0]=='u') && t[1]!='f' &&
    std::all_of(t.begin()+1,t.end(),[](char c){return c>='0' && c<='9';});}
// Clones the expression at `root` into `doc` (appending) with family coordinate `level` replaced
// by `replacement`; untouched subexpressions are shared. O(subexpression).
inline Edge substitute(Document& doc,const Edge& root,unsigned level,const Edge& replacement) {
  std::unordered_map<Id,Id> memo;
  std::vector<std::pair<Id,bool>> stack{{root.node,false}};
  while(!stack.empty()) {
    auto [id,ready]=stack.back();stack.pop_back();
    if(memo.contains(id))continue;
    if(!ready) {
      stack.emplace_back(id,true);
      for(const auto& e:doc.nodes[id].operands)if(!memo.contains(e.node))stack.emplace_back(e.node,false);
      continue;
    }
    const auto& n=doc.nodes[id];
    if(n.kind=="Index" && n.level==level){memo[id]=invalid;continue;}
    bool changed=false;
    for(const auto& e:n.operands)changed=changed || memo.at(e.node)!=e.node;
    if(!changed){memo[id]=id;continue;}
    RawNode copy=n;
    for(auto& e:copy.operands) {
      const Id to=memo.at(e.node);
      if(to==invalid) {
        Edge r=replacement;
        if(!e.conversion.empty()){r.conversion=e.conversion;r.converted_type=e.converted_type;}
        e=r;
      } else e.node=to;
    }
    if(doc.nodes.size()>=invalid)throw Unsupported("raw node ID overflow");
    memo[id]=Id(doc.nodes.size());doc.nodes.push_back(std::move(copy));
  }
  Edge result=root;
  const Id to=memo.at(root.node);
  if(to==invalid){result=replacement;if(!root.conversion.empty()){result.conversion=root.conversion;result.converted_type=root.converted_type;}}
  else result.node=to;
  return result;
}
inline Edge appendNode(Document& doc,RawNode n) {
  if(doc.nodes.size()>=invalid)throw Unsupported("raw node ID overflow");
  doc.nodes.push_back(std::move(n));return Edge(Id(doc.nodes.size()-1));
}
} // namespace widen_detail

// See the header comment. `families` are the right document's output families (JSON, replaced in
// place); `tensors` the mapped output tensors.
inline void widenNarrowFamilies(Document& kernel,const J& tensors) {
  using namespace widen_detail;
  auto& all=kernel.meta.at("output_families");
  std::map<std::string,uint64_t> element;
  for(const auto& m:tensors)element[m.at("right_allocation").get<std::string>()]=input_unsigned(m.at("element_bytes"));
  const auto placement=[&](const J& f) {
    const auto& n=kernel.nodes.at(Edge(f.at("body")).node);
    return n.kind=="Operation" && n.name==sentryward::scalar_fold::kPlacementOperation;
  };
  std::vector<std::size_t> narrow;
  for(std::size_t i=0;i<all.size();++i) {
    const auto& f=all[i];
    const auto it=element.find(f.at("allocation").get<std::string>());
    if(it==element.end())continue;
    const auto e=input_unsigned(f.at("element_bytes"));
    if(e && e<it->second && it->second%e==0 && it->second<=8)narrow.push_back(i);
  }
  if(narrow.empty())return;
  std::map<std::pair<Id,std::string>,int64_t> opaque;
  std::optional<std::vector<uint64_t>> levels; // per node: bit L when family coordinate L (< 64) occurs
  const auto uses=[&](const Edge& e,unsigned level)->bool {
    if(level>=64)return true;
    if(!levels) {
      levels.emplace(kernel.nodes.size(),0);
      for(Id id=0;id<kernel.nodes.size();++id) {
        const auto& n=kernel.nodes[id];uint64_t bits=0;
        if(n.kind=="Index" && n.level<64)bits|=uint64_t(1)<<n.level;
        for(const auto& o:n.operands)if(o.node<id)bits|=(*levels)[o.node];
        (*levels)[id]=bits;
      }
    }
    return e.node>=levels->size() || ((*levels)[e.node]>>level)&1;
  };
  // Whether `root` has one value at every lane t (family coordinate d = k j + t, forms[t]): an
  // expression that does not read d; one whose affine form is the same for every t; or an operation
  // all of whose operands are such (the Index of d itself is none). Processed in ascending node order
  // (operands precede users) over the part that reads d. O(that part x k), forms memoized.
  const auto invariant=[&](const Edge& root,unsigned d,std::vector<Forms>& forms)->bool {
    std::vector<Id> part;std::set<Id> seen;std::vector<Id> work{root.node};
    while(!work.empty()) {
      const Id x=work.back();work.pop_back();
      if(!uses(Edge(x),d) || !seen.insert(x).second)continue;
      for(const auto& o:kernel.nodes[x].operands)work.push_back(o.node);
    }
    part.assign(seen.begin(),seen.end());
    std::unordered_map<Id,bool> same;
    for(const Id x:part) {
      bool ok=false;
      if(auto f0=forms[0].edge(Edge(x))) {
        ok=true;
        for(std::size_t t=1;t<forms.size() && ok;++t){auto ft=forms[t].edge(Edge(x));ok=ft && differsBy(*ft,*f0,0);}
      }
      const auto& n=kernel.nodes[x];
      if(!ok && !(n.kind=="Index" && n.level==d)) {
        ok=true;
        for(const auto& o:n.operands)if(uses(o,d))ok=ok && same.at(o.node);
      }
      same[x]=ok;
    }
    return !uses(root,d) || same.at(root.node);
  };
  // A lane: a raw read (transport), the word whose byte it extracts (byte lane), or zero bits.
  enum class LaneKind {Transport,Byte,Zero};
  struct Lane {LaneKind kind;std::string name;Edge value;std::optional<Form> form;};
  const auto lane=[&](const Edge& body,unsigned e,Forms& forms)->std::optional<Lane> {
    const auto& n=kernel.nodes.at(body.node);
    if(n.kind=="InputValue" && n.operands.size()==1 && bitsType(n.type) && typeBits(n.type)==8*e &&
       bitIdentity(body.conversion,8*e)) {
      auto f=forms.edge(n.operands[0]);
      if(!f)return std::nullopt;
      return Lane{LaneKind::Transport,n.name,n.operands[0],f};
    }
    if(Z value;n.kind=="Constant" && bitsType(n.type) && typeBits(n.type)==8*e && parseIntegral(n.name,value) &&
       value==0 && bitIdentity(body.conversion,8*e))
      return Lane{LaneKind::Zero,"",body,Form{}};
    if(n.kind=="Operation" && n.name=="ExtractBits" && n.operands.size()==2 &&
       n.attributes=="width="+std::to_string(8*e) && bitsType(n.type) && typeBits(n.type)==8*e &&
       bitIdentity(body.conversion,8*e)) {
      auto f=forms.edge(n.operands[1]);
      if(!f || !f->terms.empty())return std::nullopt;
      return Lane{LaneKind::Byte,"",n.operands[0],f};
    }
    return std::nullopt;
  };
  // The element of lanes 0..k-1 (lane t at byte e t), or none.
  const auto combine=[&](const std::vector<Lane>& lanes,unsigned e,uint64_t w)->std::optional<RawNode> {
    const auto& first=lanes.front();
    for(std::size_t t=0;t<lanes.size();++t) {
      const auto& x=lanes[t];
      if(x.kind!=first.kind)return std::nullopt;
      if(x.kind==LaneKind::Zero)continue;
      if(x.kind==LaneKind::Transport) {
        if(x.name!=first.name || !differsBy(*x.form,*first.form,Z(e)*Z(uint64_t(t))))return std::nullopt;
      } else {
        if(x.value.node!=first.value.node || x.value.conversion!=first.value.conversion ||
           x.form->constant!=Z(8*e)*Z(uint64_t(t)))return std::nullopt;
      }
    }
    if(first.kind==LaneKind::Zero) {
      RawNode zero;zero.kind="Constant";zero.name="0";zero.type="b"+std::to_string(8*w);
      return zero;
    }
    if(first.kind==LaneKind::Byte) {
      const auto type=edgeType(kernel,first.value);
      if(typeBits(type)!=8*w)return std::nullopt;
      return RawNode(); // marker: the element is first.value itself
    }
    RawNode read;read.kind="InputValue";read.name=first.name;read.type="b"+std::to_string(8*w);
    read.operands={first.value};
    return read;
  };
  std::vector<bool> done(all.size());
  // One family dimension of stride e: coordinate i = k j + t.
  for(const auto i:narrow) {
    J& f=all[i];
    const auto e=unsigned(input_unsigned(f.at("element_bytes")));
    const auto w=element.at(f.at("allocation").get<std::string>());const auto k=w/e;
    auto shape=f.at("shape").get<std::vector<uint64_t>>();auto strides=f.at("strides_bytes").get<std::vector<uint64_t>>();
    if(shape.size()!=strides.size())continue;
    // A placement family (symbolic position): its value is operand 0 of the placement root, widened as
    // any family's body; its atoms are kept and must not read the dimension (they place the whole
    // element).
    const Edge root(f.at("body"));
    const bool placed=placement(f);
    if(placed && !root.conversion.empty())continue;
    const Edge body=placed?kernel.nodes.at(root.node).operands.at(0):root;
    for(unsigned d=0;d<shape.size() && !done[i];++d) {
      if(strides[d]!=e || shape[d]%k || shape[d]<k)continue;
      if(placed) {
        const auto& atoms=kernel.nodes.at(root.node).operands;
        if(std::any_of(atoms.begin()+1,atoms.end(),[&](const Edge& x){return uses(x,d);}))continue;
      }
      auto extents=shape;extents[d]=shape[d]/k;
      const uint64_t multiplier=shape[d]==k?0:k;
      const auto dependent=[&](const Edge& x){return uses(x,d);};
      std::vector<Forms> forms;forms.reserve(k);
      for(uint64_t t=0;t<k;++t)forms.emplace_back(kernel,extents,Forms::Substitution{d,multiplier,t},opaque,dependent);
      std::vector<Lane> lanes;
      for(uint64_t t=0;t<k;++t) {
        auto x=lane(body,e,forms[t]);
        if(!x)break;
        lanes.push_back(std::move(*x));
      }
      if(lanes.size()!=k)continue;
      // A byte lane's word must take the same value at every lane t of an element.
      if(lanes.front().kind==LaneKind::Byte && !invariant(lanes.front().value,d,forms))continue;
      auto element_node=combine(lanes,e,w);
      if(!element_node)continue;
      // Lane 0 of element j: coordinate d = k j (= 0 when the dimension is exactly one element).
      const Edge coordinate=multiplier?
          appendNode(kernel,[&]{RawNode r;r.kind="Operation";r.name="Multiply";r.type="u64";
            r.operands={appendNode(kernel,[&]{RawNode q;q.kind="Index";q.type="u64";q.level=d;return q;}()),
                        appendNode(kernel,[&]{RawNode q;q.kind="Constant";q.type="u64";q.name=std::to_string(k);return q;}())};
            return r;}()):
          appendNode(kernel,[&]{RawNode q;q.kind="Constant";q.type="u64";q.name="0";return q;}());
      Edge value=lanes.front().value;
      if(lanes.front().kind==LaneKind::Zero)value=appendNode(kernel,std::move(*element_node));
      else value=substitute(kernel,value,d,coordinate);
      if(lanes.front().kind==LaneKind::Transport) {
        element_node->operands={value};
        value=appendNode(kernel,std::move(*element_node));
      }
      if(placed) {
        RawNode copy=kernel.nodes.at(root.node);
        copy.operands.at(0)=value;
        value=appendNode(kernel,std::move(copy));
      }
      shape[d]/=k;strides[d]=w;
      f["shape"]=shape;f["strides_bytes"]=strides;f["element_bytes"]=w;f["body"]=edgeJson(value);
      done[i]=true;
    }
  }
  // Lane families: e-byte families at offsets o + e t with equal shapes and strides.
  // A placement family's lanes must share its placement (attributes and atom edges): the key holds
  // them, empty for an ordinary family.
  const auto placement_key=[&](const J& f) {
    J key=J::array();
    if(!placement(f))return key;
    const auto& n=kernel.nodes.at(Edge(f.at("body")).node);
    key.push_back(n.attributes);key.push_back(Edge(f.at("body")).conversion);
    for(std::size_t k=1;k<n.operands.size();++k)key.push_back(edgeJson(n.operands[k]));
    return key;
  };
  std::map<std::tuple<std::string,uint64_t,J,J,J>,std::map<uint64_t,std::size_t>> buckets;
  for(const auto i:narrow)if(!done[i]) {
    const auto& f=all[i];
    buckets[{f.at("allocation").get<std::string>(),input_unsigned(f.at("element_bytes")),f.at("shape"),f.at("strides_bytes"),
             placement_key(f)}]
        .emplace(input_unsigned(f.at("offset")),i);
  }
  std::vector<bool> drop(all.size());
  for(auto& [key,by_offset]:buckets) {
    const auto& [allocation,e64,shape_json,strides_json,placed_key]=key;
    const bool placed=!placed_key.empty();
    const auto e=unsigned(e64);const auto w=element.at(allocation);const auto k=w/e;
    const auto extents=shape_json.get<std::vector<uint64_t>>();
    Forms forms(kernel,extents,std::nullopt,opaque);
    std::set<std::size_t> used;
    for(const auto& [offset,first]:by_offset) {
      if(used.contains(first))continue;
      std::vector<std::size_t> members{first};
      for(uint64_t t=1;t<k;++t) {
        const auto it=by_offset.find(offset+e*t);
        if(it==by_offset.end() || used.contains(it->second))break;
        members.push_back(it->second);
      }
      if(members.size()!=k)continue;
      std::vector<Lane> lanes;
      if(placed && !Edge(all[first].at("body")).conversion.empty())continue;
      const auto value_of=[&](std::size_t m){
        const Edge root(all[m].at("body"));
        return placed?kernel.nodes.at(root.node).operands.at(0):root;
      };
      for(const auto m:members) {
        auto x=lane(value_of(m),e,forms);
        if(!x)break;
        lanes.push_back(std::move(*x));
      }
      if(lanes.size()!=k)continue;
      auto element_node=combine(lanes,e,w);
      if(!element_node)continue;
      Edge value=lanes.front().kind==LaneKind::Byte?lanes.front().value:appendNode(kernel,std::move(*element_node));
      if(placed) {
        RawNode copy=kernel.nodes.at(Edge(all[first].at("body")).node);
        copy.operands.at(0)=value;
        value=appendNode(kernel,std::move(copy));
      }
      J& f=all[first];
      f["element_bytes"]=w;f["body"]=edgeJson(value);
      for(const auto m:members){used.insert(m);if(m!=first)drop[m]=true;}
    }
  }
  J kept=J::array();
  for(std::size_t i=0;i<all.size();++i)if(!drop[i])kept.push_back(std::move(all[i]));
  all=std::move(kept);
}
} // namespace rg::output_alignment_detail
