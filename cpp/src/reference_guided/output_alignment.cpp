#include "comparison.hpp"
#include "sentryward/reference_guided/production.h"
#include "output_alignment_geometry.hpp"
#include "output_alignment_widen.hpp"
#include "sentryward/algorithm/base/work_bounds.h"
#include "sentryward/scalar_fold/output_family.h"
#include <array>
#include <set>
#include <numeric>

namespace rg {
using namespace output_alignment_detail;
namespace {
void appendConversion(Edge& e,const std::string& step,const std::string& type) {
  if(!e.conversion.empty())e.conversion+="; ";
  e.conversion+=step;e.converted_type=type;
}
bool extractLane(OutputAlignmentBuilder& b,Edge& value,const std::string& type,uint64_t packed,uint64_t width,uint64_t slot) {
  const auto bits=std::to_string(packed*8),wide="u"+bits,narrow="u"+std::to_string(width*8);
  if(type!="b"+bits && type!=wide)return false;
  if(type!=wide)appendConversion(value,"Bitcast("+type+" -> "+wide+")",wide);
  if(slot)value=b.op("ShiftRight",value,b.constant(slot*width*8,wide),wide);
  appendConversion(value,"Convert("+wide+" -> "+narrow+")",narrow);
  return true;
}
// One compared output piece, output-piece-<n>: the reference family (left body over left_coords)
// and the kernel family (right body over right_coords), each a dense `domain` of `width`-byte
// elements, and their dense_tensor mapping.
void emitPiece(OutputAlignmentBuilder& reference_out,OutputAlignmentBuilder& kernel_out,J& maps,uint64_t width,const std::vector<uint64_t>& domain,
    const Edge& left,const std::vector<Edge>& left_coords,const Edge& right,const std::vector<Edge>& right_coords) {
  std::vector<uint64_t> strides(domain.size());auto s=width;
  for(size_t i=domain.size();i-->0;){strides[i]=s;s=checkedExtent(Z(s)*domain[i]);}
  const auto name="output-piece-"+std::to_string(maps.size());
  const auto bindings=[](const std::vector<Edge>& xs){
    J result=J::array();for(const auto& x:xs)result.push_back(edgeJson(x));return result;};
  J common={{"allocation",name},{"offset",0},{"element_bytes",width},{"shape",domain},{"strides_bytes",strides}};
  // A compared box of a tensor with uncompared elements is partitioned in its own coordinates; the reference
  // family is the whole tensor's, so its coordinates are the box's plus the box origin.
  std::vector<Edge> shifted;
  const std::vector<Edge>* reference_coords=&left_coords;
  if(!reference_out.coordinate_origin.empty()) {
    if(reference_out.coordinate_origin.size()!=left_coords.size())throw Unsupported("uncompared region rank mismatch");
    for(size_t t=0;t<left_coords.size();++t)
      shifted.push_back(reference_out.coordinate_origin[t]?reference_out.op("Add",left_coords[t],reference_out.constant(reference_out.coordinate_origin[t])):left_coords[t]);
    reference_coords=&shifted;
  }
  common["body"]=edgeJson(left);common["coordinate_bindings"]=bindings(*reference_coords);
  reference_out.doc.meta["output_families"].push_back(common);
  common["body"]=edgeJson(right);common["coordinate_bindings"]=bindings(right_coords);
  kernel_out.doc.meta["output_families"].push_back(common);
  maps.push_back({{"kind","dense_tensor"},{"left_allocation",name},{"right_allocation",name},
    {"left_offset",0},{"right_offset",0},{"element_bytes",width},{"shape",domain},
    {"left_strides_bytes",strides},{"right_strides_bytes",strides}});
}
bool placementRoot(const Document& doc,const J& family) {
  const auto& n=doc.nodes.at(Edge(family.at("body")).node);
  return n.kind=="Operation" && n.name==sentryward::scalar_fold::kPlacementOperation;
}
// The axes the slot of a symbolic-position tensor runs over (pullPartition), as positions
// [first, first + count) of `axes` (ascending strides) when that is more than the slot axis alone:
// the slot axis (the largest stride dividing the placement coefficient) with the fewest following
// dense axes (each stride the previous stride x size) whose elementCount extent holds every write's slot
// range [base + factor x lower, base + factor x upper]. A write's base is its mixed-radix coordinate
// on those axes, from its byte offset as pullPartition decomposes it. Because the run is dense, a
// fused slot coordinate s places a write at s x the run's first stride, and its digits are the run's
// tensor coordinates. None when one axis holds every range or no run does, or a placement is not one
// pullPartition places; pullPartition then binds or refuses the slot axis alone. pullPartition checks
// every write against the fused extent again. O(writes x axes^2).
std::optional<std::pair<std::size_t,std::size_t>> slotRun(const Document& kernel,const std::vector<Axis>& axes,
    const std::vector<J>& families,uint64_t width,uint64_t origin) {
  std::optional<std::size_t> first;std::size_t count=1;
  for(const J& f:families) {
    if(!placementRoot(kernel,f))return std::nullopt;
    const auto terms=sentryward::scalar_fold::parsePlacementAttributes(kernel.nodes.at(Edge(f.at("body")).node).attributes);
    if(!terms || terms->size()!=1 || terms->front().coefficient<=0 || terms->front().lower<0)return std::nullopt;
    const auto coefficient=uint64_t(terms->front().coefficient);
    std::optional<std::size_t> axis;
    for(std::size_t i=axes.size();i-->0 && !axis;)if(coefficient%axes[i].stride==0)axis=i;
    if(!axis || (first && *first!=*axis))return std::nullopt;
    first=axis;
    const auto packed=input_unsigned(f.at("element_bytes"));
    if(!packed || packed%width)return std::nullopt;
    const Z reach=Z(coefficient/axes[*axis].stride)*terms->front().upper;
    for(uint64_t lane=0;lane<packed/width;++lane) {
      const Z offset=Z(input_unsigned(f.at("offset")))+Z(lane)*width-origin;
      if(offset<0)return std::nullopt;
      // Whether the write's range fits the run [first, first + n): its fused coordinate is what remains
      // of its offset below the axes above the run (pullPartition's decomposition), in first strides.
      const auto fits=[&](std::size_t n) {
        Z rem=offset,extent=1;
        for(std::size_t i=axes.size();i-->*first+n;)rem%=axes[i].stride;
        for(std::size_t i=*first;i<*first+n;++i)extent*=axes[i].size;
        return rem/axes[*first].stride+reach<extent;
      };
      while(!fits(count)) {
        const auto next=*first+count;
        if(next==axes.size() || Z(axes[next].stride)!=Z(axes[next-1].stride)*axes[next-1].size)return std::nullopt;
        ++count;
      }
    }
  }
  if(!first || count==1)return std::nullopt;
  return std::pair{*first,count};
}
// Family dimensions (Index levels below rank) that a placement atom reads, ascending. O(atom DAG).
std::vector<unsigned> placementAtomDimensions(const Document& doc,const Edge& atom,unsigned rank) {
  std::set<unsigned> dims;std::set<Id> seen;std::vector<Id> work{atom.node};
  while(!work.empty()) {
    const auto x=work.back();work.pop_back();if(!seen.insert(x).second)continue;
    const auto& n=doc.nodes.at(x);
    if(n.kind=="Index" && n.level<rank)dims.insert(unsigned(n.level));
    for(const auto& e:n.operands)work.push_back(e.node);
  }
  return {dims.begin(),dims.end()};
}
// At most this many arms per family from unrolling dimensions a placement atom reads.
constexpr uint64_t placement_unroll_limit=4096;
// The family dimension to unroll so that a family's box (its first member along the dimensions
// `unrolled`, lane 0) tiles every axis: binding each remaining dimension as pullPartition does
// (bindDimension, the slot axis excluded), the first axis whose terms, sorted by slope, do not tile a
// progression (tileAxis's BoxError::Holes) gives the dimension of its largest-slope term. Nullopt
// when every axis tiles or the binding fails otherwise (pullPartition then refuses).
// O(rank^2) per call.
std::optional<unsigned> holeDimension(const std::vector<Axis>& axes,unsigned slot,unsigned rank,uint64_t origin,
    const J& family,const std::vector<uint64_t>& fs,const std::vector<uint64_t>& st,const std::vector<unsigned>& unrolled,
    std::optional<unsigned> second=std::nullopt) {
  const Z offset=Z(input_unsigned(family.at("offset")))-origin;
  if(offset<0 || offset>Z(UINT64_MAX))return std::nullopt;
  std::vector<uint64_t> base(rank);
  if(offsetDigits(axes,offset.convert_to<uint64_t>(),base))return std::nullopt;
  std::vector<std::vector<Term>> terms(rank);
  for(unsigned d=0;d<fs.size();++d)
    if(fs[d]>1 && std::find(unrolled.begin(),unrolled.end(),d)==unrolled.end())
      if(bindDimension(axes,base,slot,d,fs[d],st[d],terms,second))return std::nullopt;
  for(const auto& axis:axes) {
    auto row=terms[axis.index];
    uint64_t step=1,count=1;
    if(tileAxis(row,base[axis.index],axis.size,step,count)!=BoxError::Holes)continue;
    const auto widest=std::max_element(row.begin(),row.end(),[](const Term& x,const Term& y){return x.slope<y.slope;});
    if(widest==row.end())return std::nullopt;
    return widest->dim;
  }
  return std::nullopt;
}
// A two-digit placement (the scalar fold's atoms of a two-digit position B x Q + R x M): two terms
// whose atoms are Q = Divide(Y, c) and M = Remainder(Y, c), or Q = ShiftRight(Y, s) and
// M = BitAnd(Y, 2^s - 1) with c = 2^s, of one s64 dividend Y, so that Y = c Q + M for every Y (s64
// Divide and Remainder truncate; ShiftRight is arithmetic, the mask keeps the low bits). Returns the
// index of Q's term, Y and c; nullopt for any other placement. O(1).
struct DigitPlacement {std::size_t quotient;Edge dividend;uint64_t c;};
std::optional<DigitPlacement> digitPlacement(const Document& kernel,const RawNode& n) {
  if(n.operands.size()!=3)return std::nullopt;
  const auto literal=[&](const Edge& e)->std::optional<uint64_t> {
    const auto& c=kernel.nodes.at(e.node);
    if(c.kind!="Constant" || !e.conversion.empty() || c.name.empty() || c.name.find_first_not_of("0123456789")!=std::string::npos ||
       c.name.size()>18)return std::nullopt;
    return std::stoull(c.name);
  };
  for(std::size_t qi=1;qi<=2;++qi) {
    const Edge& qe=n.operands[qi];const Edge& me=n.operands[3-qi];
    const auto& q=kernel.nodes.at(qe.node);const auto& m=kernel.nodes.at(me.node);
    if(!qe.conversion.empty() || !me.conversion.empty() || q.kind!="Operation" || m.kind!="Operation" ||
       q.type!="s64" || m.type!="s64" || q.operands.size()!=2 || m.operands.size()!=2)continue;
    const auto& y=q.operands[0];const auto& y2=m.operands[0];
    if(y.node!=y2.node || y.conversion!=y2.conversion || y.converted_type!=y2.converted_type ||
       y.pointer_provenance!=y2.pointer_provenance)continue;
    const auto a=literal(q.operands[1]),b=literal(m.operands[1]);
    if(!a || !b)continue;
    if(q.name=="Divide" && m.name=="Remainder" && *a>1 && *a==*b)return DigitPlacement{qi-1,y,*a};
    if(q.name=="ShiftRight" && m.name=="BitAnd" && *a>0 && *a<62 && *b==(uint64_t(1)<<*a)-1)
      return DigitPlacement{qi-1,y,uint64_t(1)<<*a};
  }
  return std::nullopt;
}
// Pull mode (index-function memory) for a tensor whose kernel
// families lie at symbolic positions: each family is a dense box at a constant part, moved
// along one tensor axis (the slot axis) by factor x atom (a SymbolicPlacement annotation).
// Families with equal boxes form one comparison piece over (slot axis, box):
//   body(s, j) = Select(s == base + factor x atom_n, F_n(j), ... Select(s == ..atom_1.., F_1(j),
//                InitialCell(o(s, j))))
// with the last family outermost (lifted members in unit order: the order of a reference's
// sequential row loop). The arms of one piece are pairwise disjoint for every valid input:
// memory elimination emits each final cell once per segment and its census proves segments
// disjoint or never both written at meeting ranges; lifted members of class mode are disjoint
// by the cross-unit race check. The completion is the initial contents, exact where no family
// writes. The boxes must tile the non-slot axes exactly (as for constant families).
// A two-digit placement (digitPlacement: B x Q + R x M of one dividend Y = c Q + M) moves along two
// axes, the block axis (stride B) by Q and the row axis (stride R, of size c) by M. Its slot is the
// fused coordinate s = c x block + row over both, of extent c x blocks: block = s / c and row = s % c.
// A write whose constant part is at block u and row 0 lies at block u + Q, row M with 0 <= M < c
// (its stated bounds), which is s = c u + Y (Euclidean division is unique), so its condition is
// s == c u + Y. Exact.
// Cost: O(families x rank) conditions and one clone per family body (template-sized).
// A row view of one tensor axis (rowSegments): coordinate o0 + f x row + inner of original axis
// `axis`, for a mapping whose axis `axis` is split into (row, inner) at positions axis, axis + 1;
// `rank` is the original rank.
struct RowView {unsigned axis;uint64_t o0,f;unsigned rank;};
void pullPartition(const Document& reference,const Document& kernel,const J& m,OutputAlignmentBuilder& reference_out,OutputAlignmentBuilder& kernel_out,J& maps,
    const J& reference_family,const std::vector<J>& families,bool in_place,std::optional<RowView> view=std::nullopt) {
  namespace sf=sentryward::scalar_fold;
  const auto refuse=[](const std::string& code,const std::string& message){throw Unsupported(message,code,J::object());};
  auto shape=m.at("shape").get<std::vector<uint64_t>>();
  auto steps=m.at("right_strides_bytes").get<std::vector<uint64_t>>();
  const auto width=input_unsigned(m.at("element_bytes")),origin=input_unsigned(m.at("right_offset"));
  const unsigned rank=unsigned(shape.size());
  auto axes=sortedAxes(shape,steps);
  for(std::size_t i=1;i<axes.size();++i)
    if(axes[i].stride<checkedExtent(Z(axes[i-1].stride)*axes[i-1].size))refuse("symbolic_output_placement_unsupported","overlapping output layout");
  // A slot over several dense axes (slotRun) is one axis of their elementCount extent here; the
  // coordinates below split it into the run's tensor coordinates again.
  std::vector<Axis> slot_axes;
  if(const auto run=slotRun(kernel,axes,families,width,origin)) {
    const auto begin=axes.begin()+std::ptrdiff_t(run->first);
    slot_axes.assign(begin,begin+std::ptrdiff_t(run->second));
    uint64_t extent=1;for(const auto& axis:slot_axes)extent=checkedExtent(Z(extent)*axis.size);
    *begin={begin->stride,extent,begin->index};
    axes.erase(begin+1,begin+std::ptrdiff_t(run->second));
  }
  const Edge target(reference_family.at("body"));
  const auto output_type=target.converted_type.empty()?reference.nodes.at(target.node).type:target.converted_type;
  // The reference's tensor coordinates: the original axes of a row view (RowView), else these.
  const unsigned reference_rank=view?view->rank:rank;
  const auto reference_coordinates=[&](OutputAlignmentBuilder& x,std::vector<Edge> coords) {
    if(!view)return coords;
    std::vector<Edge> original;
    for(unsigned t=0;t<view->axis;++t)original.push_back(coords[t]);
    Edge c=coords[view->axis];
    if(view->f!=1)c=x.op("Multiply",c,x.constant(view->f));
    c=x.op("Add",c,coords[view->axis+1]);
    if(view->o0)c=x.op("Add",c,x.constant(view->o0));
    original.push_back(c);
    for(unsigned t=view->axis+2;t<rank;++t)original.push_back(coords[t]);
    return original;
  };
  static constexpr auto box_messages=std::to_array<const char*>({"family stride is no multiple of a tensor stride",
      "a family dimension moves along the slot axis","unsupported fused-axis stride",
      "fused family axis crosses padding or the slot axis","fused family axis is not aligned",
      "fused family axis is not aligned","family axes overlap or leave holes","family extent outside the tensor"});
  static_assert(box_messages.size()==box_error_count);
  const auto bound=[&](std::optional<BoxError> e){
    if(e)refuse("symbolic_output_placement_unsupported",box_messages[std::size_t(*e)]);
  };
  // fixed: per family dimension, the value an unrolled dimension takes in this arm (below), else none.
  // parts: per family dimension, the piece dimensions it is the mixed-radix number of, as (piece
  // dimension, digit weight); empty for a fixed or one-element dimension.
  // shifts, scales (refined pieces only, parallel to parts): the digit is scale x its piece coordinate
  // + shift, or the shift alone when the piece dimension is no_dimension.
  struct Arm {Edge body,atom;uint64_t packed,slot,slot_base;std::vector<std::optional<uint64_t>> fixed;
              std::vector<std::vector<std::pair<unsigned,uint64_t>>> parts;std::vector<std::vector<uint64_t>> shifts={},scales={};};
  static constexpr unsigned no_dimension=~0u;
  struct Piece {
    std::vector<uint64_t> base,fs;std::vector<std::vector<Term>> terms;std::vector<Arm> arms;
    // Per tensor axis: the covered progression base + step x [0, count).
    std::vector<uint64_t> step,count;
  };
  std::map<std::tuple<uint64_t,std::vector<uint64_t>,std::vector<uint64_t>>,Piece> pieces;
  std::optional<Axis> slot;uint64_t factor=0;
  // A two-digit placement's row axis and its radix c (the slot is then the block axis).
  std::optional<Axis> second;uint64_t radix=0;
  for(const J& f:families) {
    const auto packed=input_unsigned(f.at("element_bytes"));
    if(!packed || packed%width)refuse("symbolic_output_placement_unsupported","invalid packed family");
    auto fs=f.at("shape").get<std::vector<uint64_t>>(),st=f.at("strides_bytes").get<std::vector<uint64_t>>();
    if(fs.size()!=st.size())throw Unsupported("invalid output axes");
    if(!placementRoot(kernel,f))refuse("symbolic_output_placement_unsupported","a constant family in a symbolic-position tensor");
    const Edge root(f.at("body"));
    const auto& n=kernel.nodes.at(root.node);
    const auto terms=sf::parsePlacementAttributes(n.attributes);
    if(!root.conversion.empty() || !terms || terms->size()+1!=n.operands.size())
      refuse("symbolic_output_placement_unsupported","malformed symbolic placement");
    const auto digits=terms->size()==2?digitPlacement(kernel,n):std::nullopt;
    if(terms->size()!=1 && !digits)refuse("symbolic_output_placement_unsupported","a placement with more than one atom");
    const auto& term=digits?(*terms)[digits->quotient]:terms->front();
    if(term.coefficient<=0 || term.lower<0)refuse("symbolic_output_placement_unsupported","negative placement coefficient or atom");
    // The slot axis: the largest tensor stride dividing the coefficient; one per tensor.
    std::optional<Axis> axis;uint64_t q=0;
    for(auto it=axes.rbegin();it!=axes.rend() && !axis;++it)
      if(uint64_t(term.coefficient)%it->stride==0){axis=*it;q=uint64_t(term.coefficient)/it->stride;}
    if(!axis)refuse("symbolic_output_placement_unsupported","placement coefficient is no multiple of a tensor stride");
    // A two-digit placement: the row digit M moves along its own axis of exactly c rows, both digits at
    // unit factor (the block and row strides are tensor strides), M in [0, c).
    std::optional<Axis> row;
    if(digits) {
      const auto& m=(*terms)[1-digits->quotient];
      for(auto it=axes.rbegin();it!=axes.rend() && !row;++it)if(m.coefficient>0 && uint64_t(m.coefficient)%it->stride==0)row=*it;
      if(!slot_axes.empty() || q!=1 || !row || uint64_t(m.coefficient)!=row->stride || row->index==axis->index ||
         row->size!=digits->c || m.lower<0 || uint64_t(m.upper)>=digits->c)
        refuse("symbolic_output_placement_unsupported","unsupported two-digit placement geometry");
    }
    if(slot && (slot->index!=axis->index || factor!=q || bool(second)!=bool(row) || (row && (second->index!=row->index ||
       radix!=digits->c))))refuse("symbolic_output_placement_unsupported","placements move along different axes");
    slot=axis;factor=q;second=row;radix=digits?digits->c:0;
    const Edge atom_edge=digits?digits->dividend:n.operands[1];
    // Family dimensions the atom reads (e.g. a batch dimension d with atom slot_table[d]): the family is
    // unrolled along them, one arm per value, each with the coordinate fixed in its body and atom. The
    // arms are the family's own members, so they are as disjoint as the family is (see above). Cost:
    // prod_{d in unrolled} fs[d] arms (instance enumeration along those dimensions only; capped).
    auto unrolled=placementAtomDimensions(kernel,atom_edge,unsigned(fs.size()));
    // Family dimensions whose digits do not tile one tensor axis as a progression (rows {0,1,2} and
    // {64,65,66}: slope 1 x 3 and slope 64 x 2) are unrolled the same way, so that each arm is a box:
    // per round the largest-slope term of the first such axis (holeDimension). The arms are again the
    // family's own members. Same cap.
    for(std::size_t round=0;round<fs.size();++round) {
      const auto extra=holeDimension(axes,axis->index,rank,origin,f,fs,st,unrolled,
          second?std::optional(second->index):std::nullopt);
      if(!extra)break;
      unrolled.push_back(*extra);
    }
    std::sort(unrolled.begin(),unrolled.end());
    uint64_t assignments=1;
    for(const auto d:unrolled)assignments=checkedExtent(Z(assignments)*fs[d]);
    if(assignments>sentryward::work_bounds::Bound(placement_unroll_limit))
      refuse("symbolic_output_placement_unsupported","a placement atom depends on output coordinates with more than "+
          std::to_string(placement_unroll_limit)+" values");
    for(uint64_t assignment=0;assignment<assignments;++assignment) {
    std::vector<std::optional<uint64_t>> fixed(fs.size());auto sub_fs=fs;Z shift=0;
    uint64_t r=assignment;
    for(auto it=unrolled.rbegin();it!=unrolled.rend();++it) {
      const auto d=*it;fixed[d]=r%fs[d];r/=fs[d];shift+=Z(*fixed[d])*st[d];sub_fs[d]=1;
    }
    const Z sub_offset=Z(input_unsigned(f.at("offset")))+shift;
    for(uint64_t lane=0;lane<packed/width;++lane) {
      std::vector<uint64_t> base(rank);
      if(offsetDigits(axes,checkedExtent(sub_offset+Z(lane)*width-origin),base))
        refuse("symbolic_output_placement_unsupported","output in padding");
      if(base[slot->index]+Z(factor)*Z(term.upper)>=Z(slot->size))
        refuse("symbolic_write_outside_output","a symbolic write's slot range ["+std::to_string(term.lower)+", "+
            std::to_string(term.upper)+"] leaves the mapped output tensor");
      if(second && base[second->index])refuse("symbolic_output_placement_unsupported","a two-digit write starts inside a row");
      const auto excluded2=second?std::optional(second->index):std::nullopt;
      // A family dimension fused over several tensor axes (bindDimension's mixed-radix chain) becomes
      // one piece dimension per digit, each on its own axis: coordinate j of the family dimension is
      // sum(digit x weight), and the digit of piece dimension p moves its axis at the digit's slope
      // (stride slope x axis stride). The same cells in the same order, now with one piece coordinate
      // per tensor axis, so that the reference's per-row selections meet a coordinate of their own
      // (e.g. rows x heads x dims of one page of a paged cache). Exact; O(rank x axes).
      std::vector<uint64_t> view_fs,view_st;
      std::vector<std::vector<std::pair<unsigned,uint64_t>>> parts(sub_fs.size());
      for(unsigned d=0;d<sub_fs.size();++d) {
        if(sub_fs[d]<=1)continue;
        std::vector<std::vector<Term>> scratch(rank);
        std::vector<std::pair<Term,uint64_t>> digits;  // (term, axis stride)
        if(!bindDimension(axes,base,slot->index,d,sub_fs[d],st[d],scratch,excluded2))
          for(const auto& axis:axes)for(const auto& t:scratch[axis.index])digits.push_back({t,axis.stride});
        if(digits.size()<=1) {
          parts[d].push_back({unsigned(view_fs.size()),1});view_fs.push_back(sub_fs[d]);view_st.push_back(st[d]);
          continue;
        }
        std::sort(digits.begin(),digits.end(),[](const auto& x,const auto& y){return x.first.divisor<y.first.divisor;});
        for(const auto& [t,stride]:digits) {
          parts[d].push_back({unsigned(view_fs.size()),t.divisor});
          view_fs.push_back(t.count);view_st.push_back(checkedExtent(Z(t.slope)*stride));
        }
      }
      if(view_fs.empty()){view_fs.push_back(1);view_st.push_back(width);}
      auto& piece=pieces[{checkedExtent(sub_offset+Z(lane)*width-Z(base[slot->index])*slot->stride),view_fs,view_st}];
      if(piece.arms.empty()) {
        // Each piece dimension binds as for constant families (bindDimension, tileAxis); the
        // slot axis binds none.
        piece.base=base;piece.base[slot->index]=0;piece.fs=view_fs;piece.terms.assign(rank,{});
        piece.step.assign(rank,1);piece.count.assign(rank,1);
        for(unsigned d=0;d<view_fs.size();++d)
          if(view_fs[d]>1)bound(bindDimension(axes,base,slot->index,d,view_fs[d],view_st[d],piece.terms,excluded2));
        for(const auto& axis:axes)
          bound(tileAxis(piece.terms[axis.index],base[axis.index],axis.size,
                         piece.step[axis.index],piece.count[axis.index]));
      }
      piece.arms.push_back({n.operands[0],atom_edge,packed,lane,checkedExtent(Z(base[slot->index])*(second?radix:1)),fixed,
          std::move(parts)});
    }
    }
  }
  // The boxes tile the non-slot axes: pairwise disjoint, with the right total.
  const auto slot_axis=[&](unsigned index){return index==slot->index || (second && index==second->index);};
  const uint64_t slot_extent=second?checkedExtent(Z(slot->size)*radix):slot->size;
  std::vector<std::vector<Range>> ranges;Z total=0,expected=1;
  for(const auto& axis:axes)if(!slot_axis(axis.index))expected*=axis.size;
  const auto box_ranges=[&] {
    ranges.clear();total=0;
    for(const auto& [key,piece]:pieces) {
      auto& row=ranges.emplace_back();Z count=1;
      for(const auto& axis:axes) {
        if(slot_axis(axis.index)){row.push_back({0,0,1});continue;}
        const auto extent=piece.count[axis.index];
        row.push_back({piece.base[axis.index],checkedExtent(Z(piece.base[axis.index])+Z(piece.step[axis.index])*(extent-1)),
            piece.step[axis.index]});count*=extent;
      }
      total+=count;
    }
  };
  box_ranges();
  // Swept as in partition, the widest non-slot axis on ties: the slot axis is {0} in every row.
  std::size_t sweep=0;
  for(std::size_t i=0;i<axes.size();++i)
    if(!slot_axis(axes[i].index) && (slot_axis(axes[sweep].index) || axes[i].size>axes[sweep].size))sweep=i;
  // Overlapping boxes (families of different slots that cover different parts of the same non-slot
  // cells, such as the state rows of sequences of different lengths) are refined to a common
  // partition. Each box is one progression base + s x [0, count) per non-slot axis (one term per axis
  // and piece dimension, s its slope). Per axis, L is the lcm of the steps s of the boxes that span
  // more than one coordinate there (L = 1 for dense runs), and the axis splits into the L residue
  // classes x = r + L q. A box of step s | L meets class r iff r = base (mod s), in a dense run of
  // quotients q (the box's points base + s j with j = j0 (mod L / s), j0 the first such j). Per class,
  // the cuts are at every box's first and past-last quotient there, and each box is split into the
  // cells between them: a cell is one class r and a quotient run [qa, qb), the points r + L x
  // [qa, qb), at step L. A cell is the piece of every family box covering it, each family moved to the
  // cell: coordinate c of the cell is the box's j = (first - base) / s + (L / s) x c, first = r + L qa
  // (arm.scales, arm.shifts; exact: s divides first - base and L). Two cells are equal or disjoint (one
  // class and aligned quotient runs, or different classes), so the refined pieces are disjoint boxes
  // (checked below); a family's arms over its cells are the family's own members, and the arms of a
  // cell are as disjoint as the arms of a piece (above). Exact. For dense boxes (L = 1, one class) the
  // cuts, cells and arms are the dense refinement's (scale 1). Boxes with several terms on an axis or a
  // piece dimension on several axes are not refined (refused as overlapping). At most hole_cell_limit
  // cells. Cost: O(boxes x axes x classes met) cuts, classes met <= min(count, L / s), and O(cells x
  // arms) arms, template-sized bodies.
  if(boxesOverlap(ranges,sweep)) {
    bool single=true;
    // The lcm of the steps per axis (Z; an lcm beyond 2^62 is not refined).
    std::vector<Z> lcm(rank,1);
    for(const auto& [key,piece]:pieces) {
      std::vector<unsigned> seen(piece.fs.size());
      for(const auto& axis:axes) {
        if(slot_axis(axis.index))continue;
        const auto& terms=piece.terms[axis.index];
        if(terms.size()>1 || (terms.size()==1 && (terms[0].slope==0 || terms[0].divisor!=1 || terms[0].radix ||
           terms[0].count!=piece.fs[terms[0].dim])))single=false;
        for(const auto& t:terms)++seen[t.dim];
        if(piece.count[axis.index]>1) {
          const Z s=piece.step[axis.index],g=std::gcd(lcm[axis.index].convert_to<uint64_t>(),piece.step[axis.index]);
          lcm[axis.index]=lcm[axis.index]/g*s;
          if(lcm[axis.index]>Z(uint64_t(1)<<62))single=false;
        }
      }
      for(unsigned d=0;d<piece.fs.size();++d)if(piece.fs[d]>1 && seen[d]!=1)single=false;
      if(!single)break;
    }
    if(!single)requireDisjointBoxes(ranges,sweep);
    std::vector<uint64_t> modulus(rank,1);
    for(unsigned t=0;t<rank;++t)modulus[t]=lcm[t].convert_to<uint64_t>();
    // The classes a box meets on axis t: per class, (r, first quotient, past-last quotient), in
    // ascending order of the box's first point there. For L = 1: the one class (0, base, base + count).
    struct ClassRun {uint64_t r,qa,qb;};
    const auto class_runs=[&](const Piece& piece,unsigned t) {
      std::vector<ClassRun> runs;
      const uint64_t L=modulus[t],base=piece.base[t],count=piece.count[t];
      const uint64_t s=count>1?piece.step[t]:L,period=L/s;
      for(uint64_t j0=0;j0<std::min(count,period);++j0) {
        const uint64_t x0=checkedExtent(Z(base)+Z(s)*j0),n=(count-j0+period-1)/period;
        runs.push_back({x0%L,x0/L,x0/L+n});
      }
      return runs;
    };
    // Cuts per axis and class (L = 1: the dense refinement's cuts on the one class 0).
    std::vector<std::map<uint64_t,std::vector<uint64_t>>> cuts(rank);
    {
      std::vector<std::size_t> met(rank,0);
      for(const auto& [key,piece]:pieces)for(const auto& axis:axes) {
        if(slot_axis(axis.index))continue;
        for(const auto& run:class_runs(piece,axis.index)) {
          // Each class a box meets is at least one cell of the box (the refusal below, made early).
          if(++met[axis.index]>sentryward::work_bounds::Bound(hole_cell_limit))
            refuse("symbolic_output_placement_unsupported","overlapping outputs need more than "+std::to_string(hole_cell_limit)+" cells");
          auto& c=cuts[axis.index][run.r];c.push_back(run.qa);c.push_back(run.qb);
        }
      }
    }
    for(auto& per_axis:cuts)for(auto& [r,c]:per_axis){std::sort(c.begin(),c.end());c.erase(std::unique(c.begin(),c.end()),c.end());}
    // Cells in a fixed order of the non-slot axes: descending stride (as the tensor's dimensions).
    std::vector<unsigned> order;
    for(auto it=axes.rbegin();it!=axes.rend();++it)if(!slot_axis(it->index))order.push_back(it->index);
    decltype(pieces) refined;std::size_t cells=0;
    for(const auto& [key,piece]:pieces) {
      // The piece's runs between cuts per axis (in `order`): (first point, points), at step L.
      std::vector<std::vector<std::pair<uint64_t,uint64_t>>> spans;
      for(const auto t:order) {
        auto& list=spans.emplace_back();const uint64_t L=modulus[t];
        for(const auto& run:class_runs(piece,t)) {
          const auto& c=cuts[t].at(run.r);
          for(auto it=std::lower_bound(c.begin(),c.end(),run.qa);it!=c.end() && *it<run.qb;++it) {
            const uint64_t qb=std::min<uint64_t>(std::next(it)==c.end()?run.qb:*std::next(it),run.qb);
            list.push_back({checkedExtent(Z(run.r)+Z(L)*(*it)),qb-*it});
          }
        }
      }
      // The axis of each piece dimension (its one term).
      std::vector<std::optional<unsigned>> dim_axis(piece.fs.size());
      for(const auto t:order)for(const auto& term:piece.terms[t])dim_axis[term.dim]=t;
      std::vector<std::size_t> at(order.size());
      while(true) {
        if(++cells>sentryward::work_bounds::Bound(hole_cell_limit))
          refuse("symbolic_output_placement_unsupported","overlapping outputs need more than "+std::to_string(hole_cell_limit)+" cells");
        // The cell: per axis its first point and points (step L); its piece dimensions, one per axis of
        // more than one point.
        std::vector<uint64_t> cell_base(rank,0),cell_fs,cell_st;std::map<unsigned,unsigned> axis_dim;
        uint64_t cell_offset=0;
        for(std::size_t k=0;k<order.size();++k) {
          const auto t=order[k];const auto [first,points]=spans[k][at[k]];
          cell_base[t]=first;cell_offset=checkedExtent(Z(cell_offset)+Z(first)*steps[t]);
          if(points>1){axis_dim[t]=unsigned(cell_fs.size());cell_fs.push_back(points);cell_st.push_back(checkedExtent(Z(steps[t])*modulus[t]));}
        }
        if(cell_fs.empty()){cell_fs.push_back(1);cell_st.push_back(width);}
        auto& cell=refined[{cell_offset,cell_fs,cell_st}];
        if(cell.arms.empty()) {
          cell.base=cell_base;cell.fs=cell_fs;cell.terms.assign(rank,{});cell.step.assign(rank,1);cell.count.assign(rank,1);
          for(const auto& [t,d]:axis_dim) {
            cell.terms[t].push_back({d,1,0,modulus[t],cell_fs[d]});cell.count[t]=cell_fs[d];cell.step[t]=modulus[t];
          }
        }
        for(auto arm:piece.arms) {
          arm.shifts.assign(arm.parts.size(),{});arm.scales.assign(arm.parts.size(),{});
          for(std::size_t d=0;d<arm.parts.size();++d)for(auto& [pd,weight]:arm.parts[d]) {
            const auto t=dim_axis.at(pd);
            uint64_t shift=0,scale=1;unsigned target=no_dimension;
            if(t) {
              // The box's step on its axis (count > 1: the piece dimension spans it).
              const uint64_t s=piece.step[*t];
              shift=(cell_base[*t]-piece.base[*t])/s;
              if(const auto found=axis_dim.find(*t);found!=axis_dim.end()){target=found->second;scale=modulus[*t]/s;}
            }
            arm.shifts[d].push_back(shift);arm.scales[d].push_back(scale);pd=target;
          }
          cell.arms.push_back(std::move(arm));
        }
        std::size_t k=order.size();
        while(k-->0){if(++at[k]<spans[k].size())break;at[k]=0;}
        if(k==std::size_t(-1))break;
      }
    }
    pieces=std::move(refined);
    box_ranges();
  }
  requireDisjointBoxes(ranges,sweep);
  // Holes of an in-place output: non-slot cells no family box covers hold the initial contents at
  // every slot (as the completion of each piece below); they are compared as pieces of their own
  // (uncoveredBoxes).
  std::vector<std::size_t> nonslot;
  for(std::size_t i=0;i<axes.size();++i)if(!slot_axis(axes[i].index))nonslot.push_back(i);
  std::vector<std::vector<Range>> holes;
  if(total!=expected) {
    std::vector<uint64_t> sizes;for(const auto i:nonslot)sizes.push_back(axes[i].size);
    std::vector<std::vector<Range>> covered;
    for(const auto& row:ranges){auto& c=covered.emplace_back();for(const auto i:nonslot)c.push_back(row[i]);}
    auto found=!in_place || sizes.empty()?std::nullopt:uncoveredBoxes(sizes,covered,sentryward::work_bounds::Bound(hole_cell_limit));
    if(!found || total+boxPoints(*found)!=expected)throw Unsupported("incomplete output coverage");
    holes=std::move(*found);
  }
  const auto convert=[](Edge e,const std::string& from,const std::string& to) {
    if(from!=to)appendConversion(e,"Convert("+from+" -> "+to+")",to);
    return e;
  };
  const auto type_of=[&](const Edge& e){return e.converted_type.empty()?kernel_out.doc.nodes.at(e.node).type:e.converted_type;};
  // Tensor coordinates of a piece (index 0 is the slot axis): the fused slot digits, the slot, and
  // `nonslot_coordinate(t)` for the other axes.
  const auto pull_coordinates=[&](OutputAlignmentBuilder& x,const auto& nonslot_coordinate) {
    std::vector<Edge> coords(rank,x.constant(0));
    for(unsigned t=0;t<rank;++t) {
      if(shape[t]<=1)continue;
      // A two-digit slot: block = s / c, row = s % c.
      if(second && t==second->index){coords[t]=x.op("Remainder",x.index(0),x.constant(radix));continue;}
      if(second && t==slot->index){coords[t]=x.op("Divide",x.index(0),x.constant(radix));continue;}
      const auto fused=std::find_if(slot_axes.begin(),slot_axes.end(),[&](const Axis& s){return s.index==t;});
      if(fused!=slot_axes.end()) {
        // A digit of the fused slot coordinate; the last digit is the quotient (s < extent).
        Edge digit=x.index(0);
        if(fused->stride!=slot_axes.front().stride)digit=x.op("Divide",digit,x.constant(fused->stride/slot_axes.front().stride));
        if(std::next(fused)!=slot_axes.end())digit=x.op("Remainder",digit,x.constant(fused->size));
        coords[t]=digit;continue;
      }
      if(t==slot->index){coords[t]=x.index(0);continue;}
      coords[t]=nonslot_coordinate(t);
    }
    return coords;
  };
  // The initial contents of the output cell at tensor coordinates `coords` (builder b).
  const auto initial_cell=[&](const std::vector<Edge>& coords) {
    Edge offset=kernel_out.constant(origin);
    for(unsigned t=0;t<rank;++t)offset=kernel_out.op("Add",offset,kernel_out.op("Multiply",coords[t],kernel_out.constant(steps[t])));
    RawNode cell;cell.kind="InputValue";cell.name=m.at("right_allocation").get<std::string>();cell.type=output_type;
    cell.operands={offset};
    return kernel_out.add(std::move(cell));
  };
  for(const auto& [key,piece]:pieces) {
    // Piece coordinates: index 0 is the slot axis; 1 + d is family dimension d.
    const unsigned piece_rank=unsigned(piece.fs.size())+1;
    std::vector<uint64_t> domain{slot_extent};domain.insert(domain.end(),piece.fs.begin(),piece.fs.end());
    // A digit takes its Remainder unless its quotient stays below the radix (single terms and the
    // outermost digit of a fused dimension).
    const auto remainder=[&](const Term& t){return t.radix && t.radix<piece.fs[t.dim]/t.divisor;};
    const auto tensor_coordinates=[&](OutputAlignmentBuilder& x) {
      return pull_coordinates(x,[&](unsigned t){return axisCoordinate(x,piece.base[t],piece.terms[t],1,remainder);});
    };
    const auto left_coords=reference_coordinates(reference_out,tensor_coordinates(reference_out)),right_coords=tensor_coordinates(kernel_out);
    Edge body=initial_cell(right_coords);
    for(const auto& arm:piece.arms) {
      // Family dimension d is the mixed-radix number of its piece coordinates 1 + p (arm.parts), or the
      // arm's fixed value of an unrolled dimension.
      std::vector<Edge> family_coords;
      for(unsigned d=0;d<arm.fixed.size();++d) {
        if(arm.fixed[d]){family_coords.push_back(kernel_out.constant(*arm.fixed[d]));continue;}
        if(arm.parts[d].empty()){family_coords.push_back(kernel_out.constant(0));continue;}
        std::optional<Edge> coordinate;
        for(std::size_t i=0;i<arm.parts[d].size();++i) {
          const auto [p,weight]=arm.parts[d][i];
          const uint64_t shift=arm.shifts.empty()?0:arm.shifts[d][i],scale=arm.scales.empty()?1:arm.scales[d][i];
          Edge digit=p==no_dimension?kernel_out.constant(shift):kernel_out.index(1+p);
          if(p!=no_dimension && scale!=1)digit=kernel_out.op("Multiply",digit,kernel_out.constant(scale));
          if(p!=no_dimension && shift)digit=kernel_out.op("Add",digit,kernel_out.constant(shift));
          if(weight!=1)digit=kernel_out.op("Multiply",digit,kernel_out.constant(weight));
          coordinate=coordinate?kernel_out.op("Add",*coordinate,digit):digit;
        }
        family_coords.push_back(*coordinate);
      }
      const auto family_rank=unsigned(arm.fixed.size());
      Edge value=kernel_out.clone(kernel,arm.body,family_coords,family_rank,piece_rank);
      if(arm.packed!=width && !extractLane(kernel_out,value,type_of(value),arm.packed,width,arm.slot))
        refuse("symbolic_output_placement_unsupported","packed output requires unsigned bits");
      if(const auto ty=type_of(value);ty!=output_type) {
        // A trailing Bitcast(output_type -> ty) of the use is undone exactly (a bit identity).
        const auto inverse="Bitcast("+output_type+" -> "+ty+")";
        if(value.conversion.ends_with(inverse)) {
          value.conversion.resize(value.conversion.size()-inverse.size());
          while(!value.conversion.empty() && (value.conversion.back()==' ' || value.conversion.back()==';'))value.conversion.pop_back();
          const auto arrow=value.conversion.rfind("-> ");
          value.converted_type=arrow==std::string::npos?std::string():value.conversion.substr(arrow+3,value.conversion.size()-arrow-4);
          if(type_of(value)!=output_type)refuse("symbolic_output_placement_unsupported","an output arm's type differs from the tensor's");
        } else appendConversion(value,"Bitcast("+ty+" -> "+output_type+")",output_type);
      }
      Edge atom=kernel_out.clone(kernel,arm.atom,family_coords,family_rank,piece_rank);
      const auto atom_type=type_of(atom);
      if(atom_type.empty() || (atom_type[0]!='s' && atom_type[0]!='u'))refuse("symbolic_output_placement_unsupported","non-integer placement atom");
      Edge position=convert(atom,atom_type,"s64");
      if(factor!=1)position=kernel_out.op("Multiply",position,kernel_out.constant(factor,"s64"),"s64");
      if(arm.slot_base)position=kernel_out.op("Add",kernel_out.constant(arm.slot_base,"s64"),position,"s64");
      RawNode select;select.kind="Operation";select.name="Select";select.type=output_type;
      select.operands={kernel_out.op("Equal",convert(kernel_out.index(0),"u64","s64"),position,"pred"),value,body};
      body=kernel_out.add(std::move(select));
    }
    std::vector<Edge> identity;for(unsigned i=0;i<piece_rank;++i)identity.push_back(kernel_out.index(i));
    const Edge reference_body=reference_out.source(reference,target,reference_rank);
    emitPiece(reference_out,kernel_out,maps,width,domain,reference_body,left_coords,body,identity);
  }
  // A hole piece: (slot, the hole's runs on the non-slot axes); the kernel side is the cell's
  // initial contents. O(holes x rank).
  for(const auto& hole:holes) {
    std::vector<uint64_t> domain{slot_extent};std::map<unsigned,std::pair<const Range*,unsigned>> run;
    for(std::size_t k=0;k<nonslot.size();++k) {
      const auto& r=hole[k];const auto count=(r.last-r.first)/r.step+1;
      unsigned level=0;if(count>1){level=unsigned(domain.size());domain.push_back(count);}
      run[axes[nonslot[k]].index]={&r,level};
    }
    const auto coordinates=[&](OutputAlignmentBuilder& x) {
      return pull_coordinates(x,[&](unsigned t) {
        const auto& [r,level]=run.at(t);
        Edge c=x.constant(r->first);
        if(level)c=x.op("Add",c,r->step==1?x.index(level):x.op("Multiply",x.index(level),x.constant(r->step)));
        return c;
      });
    };
    const auto left_coords=reference_coordinates(reference_out,coordinates(reference_out)),right_coords=coordinates(kernel_out);
    std::vector<Edge> identity;for(unsigned i=0;i<domain.size();++i)identity.push_back(kernel_out.index(i));
    emitPiece(reference_out,kernel_out,maps,width,domain,reference_out.source(reference,target,reference_rank),left_coords,initial_cell(right_coords),identity);
  }
}
// Row views of a tensor whose two-digit families (digitPlacement) step rows of R bytes along an axis of
// smaller stride s (R = f x s, f > 1; a flat byte cache of padded blocks): per row stride R, the
// segment [o0, o0 + c f) of that axis, o0 the least base of its families there, is viewed as c rows of
// f elements (RowView), which pullPartition places as two slot axes. Segments must be disjoint and
// inside the axis, and every family of a segment must start inside its first row. Returns, per
// segment in axis order, (view, its families); nullopt when some family is no such two-digit family
// or its row stride is a tensor stride (pullPartition then places the tensor as it is). O(families x
// rank).
struct RowSegment {RowView view;uint64_t c;std::vector<J> families;};
std::optional<std::vector<RowSegment>> rowSegments(const Document& kernel,const J& m,const std::vector<J>& families) {
  namespace sf=sentryward::scalar_fold;
  const auto shape=m.at("shape").get<std::vector<uint64_t>>();
  const auto steps=m.at("right_strides_bytes").get<std::vector<uint64_t>>();
  const auto origin=input_unsigned(m.at("right_offset"));
  const auto axes=sortedAxes(shape,steps);
  std::map<uint64_t,RowSegment> by_stride;
  std::optional<unsigned> split_axis;
  for(const J& f:families) {
    if(!placementRoot(kernel,f))return std::nullopt;
    const auto& n=kernel.nodes.at(Edge(f.at("body")).node);
    const auto terms=sf::parsePlacementAttributes(n.attributes);
    const auto digits=terms && terms->size()==2?digitPlacement(kernel,n):std::nullopt;
    if(!digits)return std::nullopt;
    const auto& r=(*terms)[1-digits->quotient];
    if(r.coefficient<=0)return std::nullopt;
    const auto home=std::find_if(axes.rbegin(),axes.rend(),[&](const Axis& x){return uint64_t(r.coefficient)%x.stride==0;});
    if(home==axes.rend() || uint64_t(r.coefficient)==home->stride)return std::nullopt;
    if(split_axis && *split_axis!=home->index)return std::nullopt;
    split_axis=home->index;
    const Z offset=Z(input_unsigned(f.at("offset")))-origin;
    if(offset<0)return std::nullopt;
    std::vector<uint64_t> coordinates(shape.size());
    offsetDigits(axes,offset.convert_to<uint64_t>(),coordinates);
    const uint64_t base=coordinates[home->index];
    const uint64_t factor=uint64_t(r.coefficient)/home->stride;
    auto [at,added]=by_stride.try_emplace(uint64_t(r.coefficient),RowSegment{{home->index,base,factor,unsigned(shape.size())},digits->c,{}});
    if(!added && at->second.c!=digits->c)return std::nullopt;
    at->second.view.o0=std::min(at->second.view.o0,base);
    at->second.families.push_back(f);
  }
  if(by_stride.empty())return std::nullopt;
  std::vector<RowSegment> segments;
  for(auto& [stride,segment]:by_stride)segments.push_back(std::move(segment));
  std::sort(segments.begin(),segments.end(),[](const auto& x,const auto& y){return x.view.o0<y.view.o0;});
  const auto size=shape[*split_axis];
  for(std::size_t i=0;i<segments.size();++i) {
    const auto end=Z(segments[i].view.o0)+Z(segments[i].c)*segments[i].view.f;
    if(end>Z(size) || (i+1<segments.size() && end>Z(segments[i+1].view.o0)))return std::nullopt;
  }
  return segments;
}
// The mapping of one row view: axis view.axis replaced by (c rows of stride f x s, f elements of stride
// s) from o0. O(rank).
J rowViewMapping(const J& m,const RowView& view,uint64_t c) {
  J result=m;
  for(const auto* key:{"shape","left_strides_bytes","right_strides_bytes"}) {
    auto values=m.at(key).get<std::vector<uint64_t>>();
    const bool shape=std::string_view(key)=="shape";
    const auto x=values[view.axis];
    values[view.axis]=shape?c:checkedExtent(Z(x)*view.f);
    values.insert(values.begin()+view.axis+1,shape?view.f:x);
    result[key]=values;
  }
  for(const auto& [offset,strides]:{std::pair{"left_offset","left_strides_bytes"},std::pair{"right_offset","right_strides_bytes"}})
    result[offset]=checkedExtent(Z(input_unsigned(m.at(offset)))+Z(view.o0)*m.at(strides).get<std::vector<uint64_t>>()[view.axis]);
  return result;
}
// in_place: the output allocation is also a mapped input of both sides, so a cell no family writes
// holds (and is compared as) its initial contents.
// lf: the reference family of the tensor; families: the kernel families of its mapped region.
void partition(const Document& reference,const Document& kernel,const J& m,OutputAlignmentBuilder& reference_out,OutputAlignmentBuilder& kernel_out,J& maps,
    bool in_place,const J* reference_family,std::vector<J> families) {
  auto shape=m.at("shape").get<std::vector<uint64_t>>();
  auto steps=m.at("right_strides_bytes").get<std::vector<uint64_t>>();
  const auto width=input_unsigned(m.at("element_bytes")),origin=input_unsigned(m.at("right_offset"));
  if(!width || shape.empty() || steps.size()!=shape.size())throw Unsupported("invalid output mapping");
  if(!reference_family || reference_family->at("shape")!=m.at("shape") || reference_family->at("strides_bytes")!=m.at("left_strides_bytes") ||
     reference_family->at("offset")!=m.at("left_offset") || reference_family->at("element_bytes")!=width)throw Unsupported("reference output does not match mapping");
  if(std::any_of(families.begin(),families.end(),[&](const J& f){return placementRoot(kernel,f);})) {
    // A flat cache of padded blocks: each row segment is placed as a tensor of its own (rowSegments),
    // and the cells of the split axis outside every segment are initial contents (in place only).
    if(const auto segments=rowSegments(kernel,m,families)) {
      const auto axis=segments->front().view.axis;
      for(const auto& segment:*segments)
        pullPartition(reference,kernel,rowViewMapping(m,segment.view,segment.c),reference_out,kernel_out,maps,*reference_family,segment.families,in_place,segment.view);
      uint64_t at=0;
      const auto gap=[&](uint64_t first,uint64_t last) {
        if(first>=last)return;
        if(!in_place)throw Unsupported("incomplete output coverage");
        std::vector<uint64_t> domain;std::vector<std::optional<unsigned>> level(shape.size());
        for(unsigned t=0;t<shape.size();++t) {
          const auto n=t==axis?last-first:shape[t];
          if(n>1){level[t]=unsigned(domain.size());domain.push_back(n);}
        }
        if(domain.empty())domain.push_back(1);
        const auto coordinates=[&](OutputAlignmentBuilder& x) {
          std::vector<Edge> coords;
          for(unsigned t=0;t<shape.size();++t) {
            Edge c=level[t]?x.index(*level[t]):x.constant(0);
            if(t==axis && first)c=x.op("Add",c,x.constant(first));
            coords.push_back(c);
          }
          return coords;
        };
        const auto right_coords=coordinates(kernel_out);
        Edge offset=kernel_out.constant(origin);
        for(unsigned t=0;t<shape.size();++t)offset=kernel_out.op("Add",offset,kernel_out.op("Multiply",right_coords[t],kernel_out.constant(steps[t])));
        const Edge target(reference_family->at("body"));
        RawNode cell;cell.kind="InputValue";cell.name=m.at("right_allocation").get<std::string>();
        cell.type=target.converted_type.empty()?reference.nodes.at(target.node).type:target.converted_type;
        cell.operands={offset};
        std::vector<Edge> identity;for(unsigned i=0;i<domain.size();++i)identity.push_back(kernel_out.index(i));
        emitPiece(reference_out,kernel_out,maps,width,domain,reference_out.source(reference,target,unsigned(shape.size())),coordinates(reference_out),kernel_out.add(std::move(cell)),identity);
      };
      for(const auto& segment:*segments) {
        gap(at,segment.view.o0);
        at=checkedExtent(Z(segment.view.o0)+Z(segment.c)*segment.view.f);
      }
      gap(at,shape[axis]);
      return;
    }
    pullPartition(reference,kernel,m,reference_out,kernel_out,maps,*reference_family,families,in_place);return;
  }
  std::sort(families.begin(),families.end(),[](const J& x,const J& y){return x.at("offset")<y.at("offset");});
  auto axes=sortedAxes(shape,steps,true);uint64_t extent=width;
  for(auto ax:axes){if(ax.stride<extent || ax.stride%width)throw Unsupported("overlapping output layout");extent=checkedExtent(Z(extent)+Z(ax.stride)*(ax.size-1));}
  auto emit=[&](const J& f,const std::vector<Edge>& coords,const std::vector<Edge>& right_coords,std::vector<uint64_t> domain,unsigned slot=0) {
    // Import each source DAG once, retaining its binder levels. Coordinate
    // substitution belongs to the importer's existing memoized environment,
    // not to per-output raw-DAG cloning. Bindings are evaluated simultaneously
    // in the destination output scope before entering the source scope.
    auto av=reference_out.source(reference,Edge(reference_family->at("body")),shape.size());
    auto bv=kernel_out.source(kernel,Edge(f.at("body")),f.at("shape").size());
    uint64_t packed=f.at("element_bytes");
    auto ty=bv.converted_type.empty()?kernel_out.doc.nodes.at(bv.node).type:bv.converted_type;
    const Edge reference_body(reference_family->at("body"));
    auto output_type=reference_body.converted_type.empty()?reference.nodes.at(reference_body.node).type:reference_body.converted_type;
    auto convert=[&](const std::string& step,const std::string& target){appendConversion(bv,step,target);};
    if(packed!=width) {
      if(!extractLane(kernel_out,bv,ty,packed,width,slot))throw Unsupported("packed output requires unsigned bits");
      if(output_type!=bv.converted_type)convert("Bitcast("+bv.converted_type+" -> "+output_type+")",output_type);
    } else if(const auto bits=std::to_string(width*8);ty=="b"+bits && (output_type=="s"+bits || output_type=="u"+bits)) {
      // Raw stored bytes (e.g. a compared slice of a wider store) are compared
      // as the reference's integer element, as the packed slots above. The
      // importer's output transport reinterprets raw bits as floating values.
      convert("Bitcast("+ty+" -> "+output_type+")",output_type);
    }
    emitPiece(reference_out,kernel_out,maps,width,domain,av,coords,bv,right_coords);
  };
  // Scalar strided families are APs too. Routing them to the rectangle
  // certificate falsely requires every individual family to be dense.
  bool rectangular=false;for(const auto& f:families)if(f.at("shape").size()!=1)rectangular=true;
  if(rectangular) {
    // A packed family (element_bytes = P * width) is P families of width-byte
    // elements at byte offsets slot * width; emit extracts each slot exactly.
    // A piece refers to its family in families, which outlives pieces.
    // A piece covers the family coordinates first + [0, extent) (the whole family unless split below);
    // offset is the byte offset of its first element.
    struct Piece {const J* family;uint64_t offset,slot;std::vector<uint64_t> first,extent;};
    std::vector<Piece> pieces;
    for(const auto& f:families) {
      const auto packed=input_unsigned(f.at("element_bytes"));
      if(!packed || packed%width)throw Unsupported("invalid rectangular output");
      const auto fs=f.at("shape").get<std::vector<uint64_t>>();
      for(uint64_t slot=0;slot<packed/width;++slot)
        pieces.push_back({&f,checkedExtent(Z(input_unsigned(f.at("offset")))+Z(slot)*width),slot,std::vector<uint64_t>(fs.size()),fs});
    }
    // Refine physical tensor axes by the declared family strides. A block
    // [3,30] at strides [64,2] is rectangular in (row, column/32, column%32),
    // even though it is not an AP in the original column axis. Only exact
    // divisor chains are admitted; no elements or speculative layouts.
    const auto tensor_axes=axes;
    std::vector<uint64_t> grid_shape;
    std::vector<Axis> grid_axes;
    for(const auto& axis:tensor_axes) {
      std::vector<uint64_t> cuts{1,axis.size};
      for(const auto& piece:pieces) {
        const J& f=*piece.family;
        auto fs=f.at("shape").get<std::vector<uint64_t>>(),st=f.at("strides_bytes").get<std::vector<uint64_t>>();
        if(fs.size()!=st.size())throw Unsupported("invalid output axes");
        for(unsigned i=0;i<fs.size();++i)if(fs[i]>1 && st[i]%axis.stride==0) {
          auto c=st[i]/axis.stride;
          if(c>1 && c<axis.size && axis.size%c==0)cuts.push_back(c);
        }
      }
      std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
      bool chain=true;for(size_t i=1;i<cuts.size();++i)chain&=cuts[i]%cuts[i-1]==0;
      if(!chain)cuts={1,axis.size};
      for(size_t i=1;i<cuts.size();++i) {
        auto size=cuts[i]/cuts[i-1];
        grid_axes.push_back({checkedExtent(Z(axis.stride)*cuts[i-1]),size,unsigned(grid_shape.size())});
        grid_shape.push_back(size);
      }
    }
    axes=std::move(grid_axes);
    static constexpr auto box_messages=std::to_array<const char*>({"unsupported rectangular stride",
        "unsupported rectangular stride","unsupported fused-axis stride","fused axis crosses padding",
        "fused axis is not aligned","fused axis partial extent","output axes overlap or leave holes",
        "output extent outside tensor"});
    static_assert(box_messages.size()==box_error_count);
    struct Box {std::vector<uint64_t> base,count,step;std::vector<std::vector<Term>> bindings;};
    std::vector<Box> boxes;std::vector<std::vector<Range>> ranges;Z total=0;
    // The box of a piece on the grid axes, or why it is none.
    const auto place=[&](const Piece& piece,Box& box)->std::optional<BoxError> {
      const J& f=*piece.family;
      auto fs=piece.extent,st=f.at("strides_bytes").get<std::vector<uint64_t>>();
      if(fs.empty() || fs.size()!=st.size())throw Unsupported("invalid rectangular output");
      box=Box{std::vector<uint64_t>(grid_shape.size()),std::vector<uint64_t>(grid_shape.size(),1),std::vector<uint64_t>(grid_shape.size(),1),std::vector<std::vector<Term>>(grid_shape.size())};
      if(offsetDigits(axes,checkedExtent(Z(piece.offset)-origin),box.base,true))throw Unsupported("output in padding");
      for(unsigned dim=0;dim<fs.size();++dim)
        if(fs[dim]>1)if(auto e=bindDimension(axes,box.base,std::nullopt,dim,fs[dim],st[dim],box.bindings))return e;
      for(unsigned axis=0;axis<grid_shape.size();++axis) {
        // Each tensor axis can be an AP, not necessarily a dense interval.
        // Mixed-radix family axes must still tile that AP exactly. Tiled on a copy: the
        // coordinates below add the digits in binding order.
        auto terms=box.bindings[axis];
        if(auto e=tileAxis(terms,box.base[axis],grid_shape[axis],box.step[axis],box.count[axis]))return e;
      }
      return std::nullopt;
    };
    // The refusal of a piece that is no box: the reason, then the family dimensions (extent x byte
    // stride), the piece's byte offset from the tensor origin and the grid axes (size x byte stride),
    // so that the failing geometry is named. Text only; O(rank).
    const auto refusePiece=[&](BoxError e,const Piece& piece) {
      std::string text=box_messages[std::size_t(e)];
      const auto st=piece.family->at("strides_bytes").get<std::vector<uint64_t>>();
      text+=" (family";
      for(std::size_t d=0;d<piece.extent.size() && d<st.size();++d)
        text+=" "+std::to_string(piece.extent[d])+"x"+std::to_string(st[d])+"B";
      text+="; offset "+std::to_string(piece.offset-origin)+" B; grid axes";
      for(const auto& axis:axes)text+=" "+std::to_string(axis.size)+"x"+std::to_string(axis.stride)+"B";
      throw Unsupported(text+")");
    };
    std::vector<Piece> placed;
    const auto record=[&](const Piece& piece,Box box) {
      total+=elementCount(box.count);
      auto& row=ranges.emplace_back();
      for(unsigned i=0;i<grid_shape.size();++i)row.push_back({box.base[i],checkedExtent(Z(box.base[i])+Z(box.step[i])*(box.count[i]-1)),box.step[i]});
      boxes.push_back(std::move(box));placed.push_back(piece);
    };
    for(const auto& piece:pieces) {
      Box box;
      const auto error=place(piece,box);
      if(!error){record(piece,std::move(box));continue;}
      // A piece is no box when a dimension crosses an axis boundary, e.g. a run of words that wraps
      // from the end of one row into the next. Its parts (splitPiece) are placed instead, all or none.
      const auto strides=piece.family->at("strides_bytes").get<std::vector<uint64_t>>();
      auto parts=splitPiece(axes,origin,piece.offset,piece.extent,strides);
      // A piece whose dimension needs more cuts than splitPiece makes: its runs, one per part.
      if(parts.empty())parts=splitRuns(axes,origin,piece.offset,piece.extent,strides);
      if(parts.empty())refusePiece(*error,piece);
      for(const auto& cut:parts) {
        auto part=piece;part.offset=cut.offset;
        for(std::size_t d=0;d<part.first.size();++d){part.first[d]+=cut.first[d];part.extent[d]=cut.extent[d];}
        // A part that is no box, or lies outside the tensor, leaves the piece's own refusal.
        bool boxed=false;
        try{boxed=!place(part,box);}catch(const Unsupported&){}
        if(!boxed)refusePiece(*error,piece);
        record(part,std::move(box));
      }
    }
    pieces=std::move(placed);
    // Pairwise disjointness, swept along the grid axis with the fewest tested pairs
    // (the widest on ties): only boxes whose ranges on that axis meet are compared
    // on every axis (not all pairs).
    // Without grid axes the tensor is one element, which every box covers.
    if(grid_shape.empty() && boxes.size()>1)throw Unsupported("overlapping outputs");
    unsigned sweep=0;
    for(unsigned i=1;i<grid_shape.size();++i)if(grid_shape[i]>grid_shape[sweep])sweep=i;
    requireDisjointBoxes(ranges,sweep);
    // Holes of an in-place output: grid cells no box covers keep their initial contents
    // (uncoveredBoxes); each is compared as a piece whose kernel side is that content.
    std::vector<std::vector<Range>> holes;
    if(total!=elementCount(shape)) {
      std::optional<std::vector<std::vector<Range>>> found;
      if(in_place && !grid_shape.empty())found=uncoveredBoxes(grid_shape,ranges,sentryward::work_bounds::Bound(hole_cell_limit));
      if(!found || total+boxPoints(*found)!=Z(elementCount(shape)))throw Unsupported("incomplete output coverage");
      holes=std::move(*found);
    }
    // Tensor coordinates from grid coordinates (each grid axis refines one tensor axis).
    const auto tensor_coordinates=[&](OutputAlignmentBuilder& x,const std::vector<Edge>& grid_coords) {
      std::vector<Edge> coords(shape.size(),x.constant(0));
      for(const auto& axis:axes) {
        auto parent=std::find_if(tensor_axes.rbegin(),tensor_axes.rend(),[&](Axis t){return axis.stride>=t.stride;});
        if(parent==tensor_axes.rend() || axis.stride%parent->stride)throw Unsupported("invalid output axis refinement");
        auto c=grid_coords[axis.index];auto factor=axis.stride/parent->stride;
        if(factor!=1)c=x.op("Multiply",c,x.constant(factor));
        coords[parent->index]=x.op("Add",coords[parent->index],c);
      }
      return coords;
    };
    for(const auto& hole:holes) {
      std::vector<uint64_t> domain;
      const auto grid=[&](OutputAlignmentBuilder& x) {
        std::vector<Edge> g;unsigned level=0;
        for(const auto& r:hole) {
          Edge c=x.constant(r.first);
          if(r.first!=r.last) {
            Edge j=x.index(level++);
            c=x.op("Add",c,r.step==1?j:x.op("Multiply",j,x.constant(r.step)));
          }
          g.push_back(c);
        }
        return g;
      };
      for(const auto& r:hole)if(r.first!=r.last)domain.push_back((r.last-r.first)/r.step+1);
      if(domain.empty())domain.push_back(1);
      const auto left_coords=tensor_coordinates(reference_out,grid(reference_out)),cell_coords=tensor_coordinates(kernel_out,grid(kernel_out));
      Edge offset=kernel_out.constant(origin);
      for(unsigned t=0;t<shape.size();++t)offset=kernel_out.op("Add",offset,kernel_out.op("Multiply",cell_coords[t],kernel_out.constant(steps[t])));
      const Edge reference_body(reference_family->at("body"));
      RawNode cell;cell.kind="InputValue";cell.name=m.at("right_allocation").get<std::string>();
      cell.type=reference_body.converted_type.empty()?reference.nodes.at(reference_body.node).type:reference_body.converted_type;
      cell.operands={offset};
      std::vector<Edge> identity;for(unsigned i=0;i<domain.size();++i)identity.push_back(kernel_out.index(i));
      emitPiece(reference_out,kernel_out,maps,width,domain,reference_out.source(reference,reference_body,shape.size()),left_coords,kernel_out.add(std::move(cell)),identity);
    }
    for(size_t i=0;i<pieces.size();++i) {
      auto& box=boxes[i];std::vector<Edge> coords(shape.size(),reference_out.constant(0)),right_coords;
      std::vector<Edge> grid_coords;
      for(unsigned axis=0;axis<grid_shape.size();++axis)
        grid_coords.push_back(axisCoordinate(reference_out,box.base[axis],box.bindings[axis],0,
                                             [](const Term& t){return t.radix!=0;}));
      for(const auto& axis:axes) {
        auto parent=std::find_if(tensor_axes.rbegin(),tensor_axes.rend(),[&](Axis t){return axis.stride>=t.stride;});
        if(parent==tensor_axes.rend() || axis.stride%parent->stride)throw Unsupported("invalid output axis refinement");
        auto x=grid_coords[axis.index];auto factor=axis.stride/parent->stride;
        if(factor!=1)x=reference_out.op("Multiply",x,reference_out.constant(factor));
        coords[parent->index]=reference_out.op("Add",coords[parent->index],x);
      }
      const J& f=*pieces[i].family;
      for(unsigned j=0;j<f.at("shape").size();++j)
        right_coords.push_back(pieces[i].first[j]?kernel_out.op("Add",kernel_out.constant(pieces[i].first[j]),kernel_out.index(j)):kernel_out.index(j));
      emit(f,coords,right_coords,pieces[i].extent,pieces[i].slot);
    }
    return;
  }
  // Every element is placed on a tensor element below (none in padding), the
  // elements are disjoint, and there are as many as tensor elements: a bijection.
  std::vector<Range> ranges;Z total=0;
  for(const auto& f:families) {
    auto packed=input_unsigned(f.at("element_bytes")),count=input_unsigned(f.at("shape")[0]),step=input_unsigned(f.at("strides_bytes")[0]);
    auto begin=checkedExtent(Z(input_unsigned(f.at("offset")))-origin);
    if(!packed || packed%width || !count || step<packed || step%width || begin%width || Z(begin)+Z(count-1)*step+packed>extent)throw Unsupported("invalid packed output range");
    total+=Z(count)*packed;
    for(uint64_t slot=0;slot<packed/width;++slot)ranges.push_back({begin/width+slot,checkedExtent(Z(begin/width+slot)+Z(count-1)*(step/width)),step/width});
  }
  // Holes of an in-place output with a dense layout (each element index e at byte e x width):
  // the element runs no family covers (uncoveredRuns) keep their initial contents and are compared
  // as runs of their own below.
  std::vector<Range> holes;
  if(total!=Z(elementCount(shape))*width) {
    bool dense=in_place;uint64_t next=width;
    for(const auto& axis:axes){dense=dense && axis.stride==next;next=checkedExtent(Z(next)*axis.size);}
    std::optional<std::vector<Range>> found;
    if(dense)found=uncoveredRuns(ranges,elementCount(shape),sentryward::work_bounds::Bound(hole_cell_limit));
    Z filled=0;if(found)for(const auto& r:*found)filled+=Z((r.last-r.first)/r.step+1);
    if(!found || total+filled*width!=Z(elementCount(shape))*width)throw Unsupported("incomplete output coverage");
    holes=std::move(*found);
  }
  requireDisjointRanges(ranges);
  // The runs of `size` elements from byte `begin` (relative to the origin) at byte `step` along the
  // tensor axes: each run is a progression along one axis from `base`, passed to place(base, slopes,
  // first element, count).
  const auto runs=[&](uint64_t begin,uint64_t step,uint64_t size,const auto& place) {
    for(uint64_t start=0;start<size;) {
      const auto offset=checkedExtent(Z(begin)+Z(start)*step);
      std::vector<uint64_t> base(shape.size()),residue(shape.size()),slopes(shape.size());
      if(offsetDigits(axes,offset,base,true,&residue))throw Unsupported("output in padding");
      auto count=size-start,delta=step;
      for(auto it=axes.rbegin();it!=axes.rend();++it){if(delta%it->stride==0){auto slope=delta/it->stride;if(slope)count=std::min(count,(it->size-1-base[it->index])/slope+1);slopes[it->index]=slope;delta=0;}else count=std::min(count,(it->stride-1-residue[it->index])/delta+1);}
      // A step no axis absorbs moves inside one innermost element window, past
      // the element: the next element is placed (or refused) on its own.
      if(delta)count=std::min<uint64_t>(count,1);
      if(!count)throw Unsupported("empty output partition");
      place(base,slopes,start,count);start+=count;
    }
  };
  const auto coordinates=[&](OutputAlignmentBuilder& x,const std::vector<uint64_t>& base,const std::vector<uint64_t>& slopes) {
    std::vector<Edge> coords;
    for(unsigned j=0;j<shape.size();++j)coords.push_back(x.op("Add",x.constant(base[j]),x.op("Multiply",x.index(0),x.constant(slopes[j]))));
    return coords;
  };
  for(const auto& f:families) {
    uint64_t packed=f.at("element_bytes"),step=f.at("strides_bytes")[0],size=f.at("shape")[0];
    for(uint64_t slot=0;slot<packed/width;++slot)
      runs(checkedExtent(Z(input_unsigned(f.at("offset")))-origin+Z(slot)*width),step,size,
           [&](const std::vector<uint64_t>& base,const std::vector<uint64_t>& slopes,uint64_t start,uint64_t count) {
        emit(f,coordinates(reference_out,base,slopes),{kernel_out.op("Add",kernel_out.constant(start),kernel_out.index(0))},{count},slot);
      });
  }
  const Edge reference_body(reference_family->at("body"));
  const auto output_type=reference_body.converted_type.empty()?reference.nodes.at(reference_body.node).type:reference_body.converted_type;
  for(const auto& hole:holes)
    runs(checkedExtent(Z(hole.first)*width),checkedExtent(Z(hole.step)*width),(hole.last-hole.first)/hole.step+1,
         [&](const std::vector<uint64_t>& base,const std::vector<uint64_t>& slopes,uint64_t,uint64_t count) {
      const auto cell_coords=coordinates(kernel_out,base,slopes);
      Edge offset=kernel_out.constant(origin);
      for(unsigned t=0;t<shape.size();++t)offset=kernel_out.op("Add",offset,kernel_out.op("Multiply",cell_coords[t],kernel_out.constant(steps[t])));
      RawNode cell;cell.kind="InputValue";cell.name=m.at("right_allocation").get<std::string>();cell.type=output_type;
      cell.operands={offset};
      emitPiece(reference_out,kernel_out,maps,width,{count},reference_out.source(reference,reference_body,shape.size()),coordinates(reference_out,base,slopes),
                kernel_out.add(std::move(cell)),{kernel_out.index(0)});
    });
}
// Kernel allocations the input declares uncompared (a pointer declaration's "compare": false, carried
// here as "uncompared_outputs"): workspaces or caches the reference does not return. Their families
// leave the comparison; every other output is aligned and compared. Each must be a kernel
// output that the binding does not map (`ra`: the mapped kernel allocations); otherwise the declaration
// is an input error. O(families + declarations).
void dropUncomparedOutputs(Document& kernel,const J& mapping,const std::set<std::string>& ra) {
  if(!mapping.contains("uncompared_outputs"))return;
  std::set<std::string> uncompared;
  for(const auto& u:mapping.at("uncompared_outputs"))uncompared.insert(u.get<std::string>());
  std::set<std::string> written;
  for(const auto& f:kernel.meta.at("output_families"))written.insert(f.at("allocation").get<std::string>());
  for(const auto& u:uncompared) {
    if(ra.contains(u))
      throw InvalidInput("an allocation declared uncompared (\"compare\": false) is an output the binding compares",
                         "uncompared_output_is_mapped",J{{"allocation",u}});
    if(!written.contains(u))
      throw InvalidInput("an allocation declared uncompared (\"compare\": false) is not an output of the kernel",
                         "uncompared_output_not_written",J{{"allocation",u}});
  }
  auto& families=kernel.meta.at("output_families");
  J kept=J::array();
  for(auto& f:families)if(!uncompared.contains(f.at("allocation").get<std::string>()))kept.push_back(std::move(f));
  families=std::move(kept);
}
// Every reference family writes a mapped reference allocation (`la`), every kernel family a mapped kernel
// allocation (`ra`). O(families).
void requireMappedFamilies(const Document& reference,const Document& kernel,const std::set<std::string>& la,
    const std::set<std::string>& ra) {
  for(const auto& f:reference.meta.at("output_families"))if(!la.contains(f.at("allocation")))throw Unsupported("unmapped reference output");
  std::set<std::string> unmapped;
  for(const auto& f:kernel.meta.at("output_families"))if(!ra.contains(f.at("allocation")))unmapped.insert(f.at("allocation").get<std::string>());
  if(!unmapped.empty())throw Unsupported("unmapped optimized output","expression_form_unsupported",J{{"allocations",unmapped}});
}
// A placement annotation is only a family root (output_family.h); anywhere else (a
// consolidated or nested use) its position would be lost.
void requirePlacementRoots(const Document& kernel) {
  // Root -> the smallest rank of the families it roots: the output coordinates its atoms may read.
  std::map<Id,std::size_t> roots;
  for(const auto& f:kernel.meta.at("output_families"))if(placementRoot(kernel,f)) {
    const auto rank=f.at("shape").size();const auto [it,fresh]=roots.emplace(Edge(f.at("body")).node,rank);
    if(!fresh)it->second=std::min(it->second,rank);
  }
  // Only nodes the families reach: widening replaces a narrow placement root by a new one and leaves
  // the old node unreferenced. O(reached nodes).
  std::vector<bool> reached(kernel.nodes.size());
  {
    std::vector<Id> work;
    for(const auto& f:kernel.meta.at("output_families"))work.push_back(Edge(f.at("body")).node);
    while(!work.empty()) {
      const auto x=work.back();work.pop_back();
      if(x>=reached.size() || reached[x])continue;
      reached[x]=true;
      for(const auto& e:kernel.nodes[x].operands)work.push_back(e.node);
    }
  }
  for(Id id=0;id<kernel.nodes.size();++id) {
    if(!reached[id])continue;
    const auto& n=kernel.nodes[id];
    if(n.kind=="Operation" && n.name==sentryward::scalar_fold::kPlacementOperation && !roots.contains(id))
      throw Unsupported("symbolic placement outside an output family root","symbolic_output_placement_unsupported",J::object());
    for(const auto& e:n.operands)if(roots.contains(e.node))
      throw Unsupported("symbolic placement used as a value","symbolic_output_placement_unsupported",J::object());
  }
  for(const auto& [id,family_rank]:roots) {
    // Atoms are exact input elements: no binder below them. An output coordinate of the family
    // (an Index below its rank) is fixed per arm by pullPartition, which unrolls that dimension.
    std::vector<Id> work(kernel.nodes[id].operands.size()>1?kernel.nodes[id].operands.size()-1:0);
    for(std::size_t k=1;k<kernel.nodes[id].operands.size();++k)work[k-1]=kernel.nodes[id].operands[k].node;
    std::set<Id> seen;
    while(!work.empty()) {
      const auto x=work.back();work.pop_back();if(!seen.insert(x).second)continue;
      const auto& n=kernel.nodes.at(x);
      if(n.kind=="Fold" || (n.kind=="Index" && n.level>=family_rank))
        throw Unsupported("a placement atom depends on a binder","symbolic_output_placement_unsupported",J::object());
      for(const auto& e:n.operands)work.push_back(e.node);
    }
  }
}
// The reference families per allocation, in document order. A reference allocation named by several
// tensors (a tuple of outputs that the binding places as slices of one kernel allocation) must have one
// family per tensor; the k-th family then pairs with the k-th tensor (alignOutputs). O(families + tensors).
std::map<std::string,std::vector<const J*>> referenceFamilies(const Document& reference,const J& tensors) {
  std::map<std::string,std::vector<const J*>> left_families;
  for(const auto& f:reference.meta.at("output_families"))left_families[f.at("allocation").get<std::string>()].push_back(&f);
  std::map<std::string,std::size_t> left_uses;
  for(const auto& m:tensors)++left_uses[m.at("left_allocation").get<std::string>()];
  for(const auto& [allocation,count]:left_uses) {
    const auto n=left_families[allocation].size();
    if(n==count)continue;
    if(count>1)throw Unsupported("duplicate mapped allocation");
    throw Unsupported(n?"reference requires one logical family per tensor":"reference output does not match mapping");
  }
  return left_families;
}
// A compared part of a mapped tensor (comparedParts): its mapping `m`, the index of its tensor, and its
// box origin in the tensor's coordinates (empty for a whole tensor).
struct ComparedPart {J m;std::size_t parent;std::vector<uint64_t> origin;};
// Per-element uncompared regions (a tensor's "uncompared" boxes, uncomparedBoxes). Such a
// tensor is compared as its compared boxes (scalar_fold::comparedBoxes: pairwise disjoint, together exactly the
// elements outside every uncompared box), each a sub-tensor with the tensor's strides at the offsets of its first
// element. Each is partitioned like a tensor of its own against the tensor's reference family restricted to the
// box (the box origin is added to the reference coordinates, emitPiece), so every compared element is compared
// exactly once and no uncompared element is read on either side. A kernel family must lie inside one compared
// box: partition refuses an element outside its box ("output outside tensor"), and a family whose first element
// is uncompared is refused by assignFamilies. Tensors without the field are parts of their own; the regions are
// reported in mapping "uncompared_element_regions". O(boxes x pieces x rank).
std::vector<ComparedPart> comparedParts(const J& tensors,J& mapping) {
  std::vector<ComparedPart> parts;
  J region_report=J::array();
  for(std::size_t i=0;i<tensors.size();++i) {
    const auto& m=tensors[i];
    const auto boxes=uncomparedBoxes(m);
    if(boxes.empty()){parts.push_back({m,i,{}});continue;}
    const auto shape=m.at("shape").get<std::vector<uint64_t>>();
    const auto ls=m.at("left_strides_bytes").get<std::vector<uint64_t>>(),rs=m.at("right_strides_bytes").get<std::vector<uint64_t>>();
    if(ls.size()!=shape.size() || rs.size()!=shape.size())throw Unsupported("invalid output mapping");
    const auto compared=sentryward::scalar_fold::comparedBoxes(shape,boxes);
    if(!compared)throw Unsupported("too many compared boxes in an output tensor with uncompared elements");
    if(compared->empty())
      throw InvalidInput("every element of an output tensor is declared uncompared","invalid_uncompared_region",
                         J{{"left_allocation",m.at("left_allocation")}});
    Z kept=0;
    for(const auto& box:*compared) {
      J part=m;part.erase("uncompared");
      std::vector<uint64_t> sub(shape.size());
      Z lo=input_unsigned(m.at("left_offset")),ro=input_unsigned(m.at("right_offset"));
      for(std::size_t t=0;t<shape.size();++t){sub[t]=box.stop[t]-box.start[t];lo+=Z(box.start[t])*ls[t];ro+=Z(box.start[t])*rs[t];}
      part["shape"]=sub;part["left_offset"]=checkedExtent(lo);part["right_offset"]=checkedExtent(ro);
      kept+=Z(elementCount(sub));
      parts.push_back({std::move(part),i,box.start});
    }
    const Z all=Z(elementCount(shape));
    region_report.push_back({{"left_allocation",m.at("left_allocation")},{"right_allocation",m.at("right_allocation")},
        {"uncompared",m.at("uncompared")},{"compared_boxes",compared->size()},
        {"compared_elements",kept.str()},{"uncompared_elements",Z(all-kept).str()}});
  }
  if(!region_report.empty())mapping["uncompared_element_regions"]=std::move(region_report);
  return parts;
}
// The byte span [offset, last byte + 1) of `shape` elements of `bytes` bytes at byte `strides` from `offset`.
std::pair<uint64_t,uint64_t> byteSpan(uint64_t offset,const J& shape,const J& strides,uint64_t bytes) {
  Z last=Z(offset)+bytes;
  for(std::size_t i=0;i<shape.size();++i){const auto n=input_unsigned(shape[i]);if(!n)throw Unsupported("empty output shape");last+=Z(n-1)*input_unsigned(strides[i]);}
  return std::pair<uint64_t,uint64_t>{offset,checkedExtent(last)};
}
// The kernel byte span of a tensor mapping.
std::pair<uint64_t,uint64_t> tensorSpan(const J& m) {
  return byteSpan(input_unsigned(m.at("right_offset")),m.at("shape"),m.at("right_strides_bytes"),input_unsigned(m.at("element_bytes")));
}
// Byte spans of the parts; the compared boxes of one tensor interleave in bytes but are disjoint by
// construction (comparedBoxes), so only parts of different tensors are checked against each other's spans
// (each sliced tensor's whole span stands for its boxes): parts of one kernel allocation whose spans meet
// refuse. Returns the parts' own spans. O(parts^2).
std::vector<std::pair<uint64_t,uint64_t>> disjointPartRegions(const std::vector<ComparedPart>& parts,const J& tensors) {
  std::vector<std::pair<uint64_t,uint64_t>> regions;
  for(const auto& part:parts)regions.push_back(tensorSpan(part.m));
  for(std::size_t i=0;i<parts.size();++i)for(std::size_t j=0;j<i;++j) {
    if(parts[i].parent==parts[j].parent)continue;
    const auto ri=parts[i].origin.empty()?regions[i]:tensorSpan(tensors[parts[i].parent]);
    const auto rj=parts[j].origin.empty()?regions[j]:tensorSpan(tensors[parts[j].parent]);
    if(parts[i].m.at("right_allocation")==parts[j].m.at("right_allocation") &&
       ri.first<rj.second && rj.first<ri.second)throw Unsupported("duplicate mapped allocation");
  }
  return regions;
}
// Whether byte `offset` is an element of the compared box `part` of the sliced tensor `m`: its coordinates
// in the whole tensor (exact digits of the nested layout, no remainder) lie in the box. O(rank).
bool inComparedBox(const ComparedPart& part,const J& m,uint64_t offset) {
  const auto shape=m.at("shape").get<std::vector<uint64_t>>(),rs=m.at("right_strides_bytes").get<std::vector<uint64_t>>();
  const auto origin=input_unsigned(m.at("right_offset"));
  if(offset<origin)return false;
  std::vector<std::size_t> order(shape.size());std::iota(order.begin(),order.end(),std::size_t(0));
  std::sort(order.begin(),order.end(),[&](std::size_t x,std::size_t y){return rs[x]>rs[y];});
  uint64_t rem=offset-origin;
  const auto box_shape=part.m.at("shape").get<std::vector<uint64_t>>();
  for(const auto t:order) {
    const uint64_t digit=shape[t]>1 && rs[t]?rem/rs[t]:0;
    if(digit>=shape[t])return false;
    rem-=digit*(shape[t]>1?rs[t]:0);
    if(digit<part.origin[t] || digit>=part.origin[t]+box_shape[t])return false;
  }
  return rem==0;
}
// The kernel families of each part: a family of an allocation of one part belongs to it; otherwise to the
// compared box that holds its first element (sliced tensors) or the part whose byte span (`regions`) holds
// its whole span. Refuses symbolic-position families of sliced or multi-slice outputs and families that
// belong to no part. O(families x parts).
std::vector<std::vector<J>> assignFamilies(const Document& kernel,const std::vector<ComparedPart>& parts,const J& tensors,
    const std::vector<std::pair<uint64_t,uint64_t>>& regions) {
  std::map<std::string,std::size_t> right_uses;
  for(const auto& part:parts)++right_uses[part.m.at("right_allocation").get<std::string>()];
  std::vector<std::vector<J>> assigned(parts.size());
  for(const auto& f:kernel.meta.at("output_families")) {
    const auto& allocation=f.at("allocation");
    std::optional<std::size_t> owner;
    bool sliced=false;
    for(std::size_t i=0;i<parts.size();++i)if(parts[i].m.at("right_allocation")==allocation) {
      sliced|=!parts[i].origin.empty();
      if(!parts[i].origin.empty() && placementRoot(kernel,f))
        throw Unsupported("a symbolic-position family in an output with uncompared elements","symbolic_output_placement_unsupported",J::object());
      if(right_uses.at(allocation.get<std::string>())==1){owner=i;break;}
      if(placementRoot(kernel,f))throw Unsupported("a symbolic-position family in a multi-slice output","symbolic_output_placement_unsupported",J::object());
      if(!parts[i].origin.empty()) {
        if(inComparedBox(parts[i],tensors[parts[i].parent],input_unsigned(f.at("offset")))){owner=i;break;}
        continue;
      }
      const auto r=byteSpan(input_unsigned(f.at("offset")),f.at("shape"),f.at("strides_bytes"),input_unsigned(f.at("element_bytes")));
      if(r.first>=regions[i].first && r.second<=regions[i].second){owner=i;break;}
    }
    if(!owner && sliced)throw Unsupported("an output family writes an uncompared element first","uncompared_element_written",J{{"allocation",allocation}});
    if(!owner)throw Unsupported("an output family lies outside every mapped slice of its allocation");
    assigned[*owner].push_back(f);
  }
  return assigned;
}
} // namespace
void alignOutputs(Document& reference,Document& kernel,J& mapping) {
  if(reference.meta.value("numerical_semantics","")!="ideal_real" || kernel.meta.value("numerical_semantics","")!="ideal_real")throw Unsupported("requires explicit ideal_real semantics");
  if(!reference.meta.value("outputs",J::array()).empty() || !kernel.meta.value("outputs",J::array()).empty())throw Unsupported("point output mapping unsupported");
  auto tensors=outputTensors(mapping);
  if(tensors.empty())throw Unsupported("empty output mapping");
  std::set<std::string> la,ra;for(const auto& m:tensors){la.insert(m.at("left_allocation"));ra.insert(m.at("right_allocation"));}
  dropUncomparedOutputs(kernel,mapping,ra);
  widenNarrowFamilies(kernel,tensors);
  requireMappedFamilies(reference,kernel,la,ra);
  requirePlacementRoots(kernel);
  const auto mapped_input=[&](const char* side,const J& allocation) {
    return mapping.contains(side) && mapping.at(side).contains("allocations") &&
           mapping.at(side).at("allocations").contains(allocation.get<std::string>());
  };
  // Tensors and families. A reference allocation named by several tensors pairs its k-th family with its
  // k-th tensor, in order (referenceFamilies). A kernel allocation named by several tensors must hold them in
  // pairwise disjoint byte ranges (disjointPartRegions); each of its families belongs to the one range that
  // contains it (assignFamilies). One tensor per allocation is the ordinary case. O(tensors^2 + families x
  // tensors).
  auto left_families=referenceFamilies(reference,tensors);
  const auto parts=comparedParts(tensors,mapping);
  const auto regions=disjointPartRegions(parts,tensors);
  auto assigned=assignFamilies(kernel,parts,tensors,regions);
  std::map<std::string,std::size_t> left_seen;
  std::vector<const J*> tensor_lf(tensors.size());
  for(std::size_t i=0;i<tensors.size();++i)
    tensor_lf[i]=left_families.at(tensors[i].at("left_allocation").get<std::string>()).at(left_seen[tensors[i].at("left_allocation").get<std::string>()]++);
  OutputAlignmentBuilder reference_out,kernel_out;J maps=J::array();
  for(std::size_t i=0;i<parts.size();++i) {
    const auto& m=parts[i].m;
    const J* reference_family=tensor_lf[parts[i].parent];
    J restricted;
    if(!parts[i].origin.empty()) {
      // The reference family restricted to the box: the box's shape at its first element's offset.
      restricted=*reference_family;restricted["shape"]=m.at("shape");restricted["offset"]=m.at("left_offset");reference_family=&restricted;
      reference_out.coordinate_origin=parts[i].origin;
    }
    partition(reference,kernel,m,reference_out,kernel_out,maps,mapped_input("left_inputs",m.at("left_allocation")) && mapped_input("right_inputs",m.at("right_allocation")),
              reference_family,std::move(assigned[i]));
    reference_out.coordinate_origin.clear();
  }
  reference=std::move(reference_out.doc);kernel=std::move(kernel_out.doc);mapping["outputs"]={{"kind","dense_tensors"},{"tensors",std::move(maps)}};
}
} // namespace rg
