#pragma once
#include "input.hpp"
#include <regex>
#include <array>
#include <functional>
#include <sstream>
#include <unordered_map>
namespace rg {
// Structural analysis before import; no kernel-name or magic-constant-only rules.
// The producer must retain explicit fma.rm semantics and a saturating input edge.
struct FloatingIdiomPlan {
  // The low 32 bits of an integer literal (decimal digits after an optional '-'); none for any other spelling.
  static std::optional<std::uint32_t> binary32_bits(const std::string &literal) {
    const size_t first=!literal.empty() && literal[0]=='-'?1:0;
    if(literal.size()==first || literal.find_first_not_of("0123456789",first)!=std::string::npos)return std::nullopt;
    return modz(Z(literal),pow2(32)).convert_to<std::uint32_t>();
  }
  std::vector<bool> rounded;
  std::vector<Id> power_source;
  std::vector<Id> log2_source;
  std::vector<Id> log1p_source;
  // Complete CUDA math library expansions (libm_templates below) by root raw node: the function and its inputs.
  // rounding: 0, or the mode ('n', 'z', 'm', 'p') of an integral rounding nvcc sank below the expansion's zero guard
  // (match_libm, rule rounded root); the value is then that rounding of the function.
  struct LibmMatch { const char *function = nullptr; std::array<Id,2> inputs{invalid,invalid}; char rounding = 0; };
  std::unordered_map<Id,LibmMatch> libm_matches;
  size_t producers=0, powers=0;
  FloatingIdiomPlan() = default;
  FloatingIdiomPlan(const std::vector<RawNode> &nodes, Arena &arena)
      : rounded(nodes.size(),false),power_source(nodes.size(),invalid),log2_source(nodes.size(),invalid),
        log1p_source(nodes.size(),invalid) {
    // A literal of `type`, or the same binary32 bits written as a 32-bit integer constant and reinterpreted
    // on this edge (`mov.b32 %r, 0f4B400001` feeding an f32 operand): compared as exact rationals.
    auto constant=[&](const Edge &e,const char *value,const char *type) {
      if(e.node>=nodes.size())return false;
      const auto &n=nodes[e.node];
      if(n.kind!="Constant" || !n.operands.empty() || !n.attributes.empty())return false;
      if(e.conversion.empty())return n.name==value && n.type==type;
      if(std::string_view(type)!="f32" || (n.type!="b32" && n.type!="u32" && n.type!="s32") ||
         e.conversion!="Bitcast("+n.type+" -> f32)" || (!e.converted_type.empty() && e.converted_type!="f32"))return false;
      // An all-ones exponent field (infinity or NaN) equals no decimal literal.
      const auto bits=binary32_bits(n.name);
      return bits && ((*bits>>23)&255u)!=255u && ieee_value(*bits,32,23)==decimal(value);
    };
    // The 32-bit integer constant 23 as a shift amount: a u32 literal, or a b32/s32/u32 literal reinterpreted
    // as another 32-bit integer type on this edge (`mov.b32 %r, 23` feeding shl.b32): the same value 23.
    auto shift_23=[&](const Edge &e) {
      if(constant(e,"23","u32"))return true;
      if(e.node>=nodes.size())return false;
      const auto &n=nodes[e.node];
      static const std::set<std::string> integer32{"b32","u32","s32"};
      if(n.kind!="Constant" || !n.operands.empty() || !n.attributes.empty() || n.name!="23" || !integer32.contains(n.type))
        return false;
      static const std::regex bitcast(R"(Bitcast\((b32|u32|s32) -> (b32|u32|s32)\))");
      std::smatch m;
      return e.conversion.empty() || (std::regex_match(e.conversion,m,bitcast) && m[1]==n.type);
    };
    for(size_t i=0;i<nodes.size();++i) {
      if((i&4095)==0)arena.check();
      const auto &shift=nodes[i];
      if(shift.kind!="Operation" || shift.name!="ShiftLeft" || shift.type!="b32" ||
         !shift.attributes.empty() || shift.operands.size()!=2 ||
         shift.operands[0].conversion!="Bitcast(f32 -> b32)" ||
         !shift_23(shift.operands[1]))continue;
      Id source=shift.operands[0].node;if(source>=i)continue;
      const auto &fma=nodes[source];
      if(fma.kind!="Operation" || fma.name!="Fma" || fma.type!="f32" ||
         (fma.attributes!="rounding=toward-negative" && fma.attributes!="rounding=toward-negative ") ||
         fma.operands.size()!=3 || !constant(fma.operands[2],"12582913","f32"))continue;
      bool multiply=false;
      for(unsigned j=0;j<2;++j)
        multiply |= constant(fma.operands[1-j],"252","f32") &&
          fma.operands[j].conversion=="Convert saturate (f32 -> f32)" &&
          fma.operands[j].node<source && nodes[fma.operands[j].node].type=="f32";
      if(!multiply)continue;
      if(!rounded[source]) {rounded[source]=true;++producers;}
      power_source[i]=source;++powers;
    }
    for(size_t i=0;i<nodes.size();++i) {
      if((i&4095)==0)arena.check();
      log2_source[i]=match_log2(nodes,Id(i));
      log1p_source[i]=match_log1p(nodes,Id(i));
      if(auto match=match_libm(nodes,Id(i)))libm_matches.emplace(Id(i),*match);
    }
  }
  // Libm expansions as ideal functions: the complete expansion of a CUDA math library function, as nvcc / libdevice
  // emit it, denotes the ideal function of its real argument(s) under ideal_real: erff -> erf, tanhf -> tanh, asinf ->
  // asin, log1pf -> log1p, logf -> log, log2f -> log2, frsqrt_rn -> 1/sqrt (two-argument templates, e.g. powf, are
  // supported by the matcher; none is recorded: nvcc specializes powf to its constant base). An expansion is recognized
  // only as a whole: every raw node from the root down to the argument (and nothing above it) must equal the recorded
  // expansion -- operation, type, attributes (rounding, flush-to-zero), edge conversions and every constant -- so a
  // polynomial with another coefficient, another range split or another guard is not this function. The argument's own
  // producer is never inspected. Each template lists its nodes in topological order, the root last; one line per node,
  //   kind|type|name|attributes|operand`operand   (#k template node k, $0 / $1 the arguments, $b the raw
  //   32-bit word of argument 0 read again from the same input element; =conversion after an operand).
  struct LibmTemplate { const char *function; unsigned arity; const char *text; };
  struct TemplateNode { std::string kind, type, name, attributes; std::vector<std::pair<int,std::string>> operands; };
  static const std::vector<std::pair<const LibmTemplate*,std::vector<TemplateNode>>> &libm_templates();
  static std::optional<LibmMatch> match_libm(const std::vector<RawNode>& nodes,Id root) {
    const auto &n=nodes[root];
    if(n.kind!="Operation")return std::nullopt;
    for(const auto &[info,t]:libm_templates()) {
      const auto &last=t.back();
      if(last.name!=n.name || last.type!=n.type || last.attributes!=n.attributes || last.operands.size()!=n.operands.size())
        continue;
      std::vector<Id> bound(t.size(),invalid);
      std::array<Id,2> inputs{invalid,invalid};
      Id bits=invalid;
      // Operand reference r (>= 0 template node, -1 / -2 arguments, -3 the argument's raw word) against raw
      // edge e of the template edge conversion c. Depth-first over the template DAG; each template node binds
      // one raw node. O(template nodes).
      std::function<bool(int,const std::string&,const Edge&)> edge=[&](int r,const std::string &c,const Edge &e) {
        if(r==-3) {
          // The word of argument 0: the same input element read as b32, or argument 0 bitcast on the edge.
          if(inputs[0]==invalid)return false;
          const auto &x=nodes[inputs[0]];
          if(e.node==inputs[0])return c.empty() && e.conversion=="Bitcast(f32 -> b32)";
          if(e.conversion!=c)return false;
          if(bits!=invalid)return e.node==bits;
          const auto &w=nodes[e.node];
          if((x.kind!="InputValue" && x.kind!="InitialCell") || w.kind!=x.kind || w.type!="b32" || x.type!="f32" ||
             w.name!=x.name || w.operands.size()!=x.operands.size())return false;
          for(size_t j=0;j<w.operands.size();++j)
            if(w.operands[j].node!=x.operands[j].node || w.operands[j].conversion!=x.operands[j].conversion)return false;
          bits=e.node;return true;
        }
        if(e.conversion!=c)return false;
        if(r<0) {
          Id &slot=inputs[-r-1];
          if(slot==invalid){ if(nodes[e.node].type!="f32")return false; slot=e.node; }
          return slot==e.node;
        }
        if(bound[r]!=invalid)return bound[r]==e.node;
        const auto &p=t[r];const auto &q=nodes[e.node];
        if(q.kind!=p.kind || q.type!=p.type || q.name!=p.name || q.attributes!=p.attributes ||
           q.operands.size()!=p.operands.size())return false;
        // Rule (commuted operands): a two-operand floating Add or Multiply equals the
        // same operation with its operands swapped (IEEE addition and multiplication are commutative, with
        // the same rounding). The swapped order is tried after the recorded one, from the same bindings.
        // Exact. O(template nodes) per retry.
        const bool commutes=p.operands.size()==2 && (p.name=="Add" || p.name=="Multiply") && p.type=="f32";
        const auto saved_bound=commutes?bound:std::vector<Id>{};const auto saved_inputs=inputs;const Id saved_bits=bits;
        bound[r]=e.node;
        bool ok=true;
        for(size_t j=0;ok && j<p.operands.size();++j)
          ok=edge(p.operands[j].first,p.operands[j].second,q.operands[j]);
        if(ok || !commutes)return ok;
        bound=saved_bound;inputs=saved_inputs;bits=saved_bits;bound[r]=e.node;
        return edge(p.operands[0].first,p.operands[0].second,q.operands[1]) &&
               edge(p.operands[1].first,p.operands[1].second,q.operands[0]);
      };
      // Rule (rounded root): nvcc sinks an integral rounding R of the expansion's value
      // (ceilf(log2f(x)): cvt.rpi) below its last zero guard, Select(p, -inf, R(y)) in place of
      // R(Select(p, -inf, y)). Every integral rounding maps -inf to -inf, so the two are equal; the expansion is
      // then matched with y and the value is R of the function. Only for a template whose root is a Select
      // with the -inf constant as its second operand and a raw third operand PtxRoundIntegral of one f32 value
      // without edge conversions. Exact. O(1) plus the match.
      char rounding=0;
      const auto rounded_root=[&]()->bool {
        const auto &tr=t.back();
        if(tr.name!="Select" || tr.operands.size()!=3 || tr.operands[1].first<0 || tr.operands[2].first<0 ||
           !tr.operands[2].second.empty() || n.operands.size()!=3 || !n.operands[2].conversion.empty())return false;
        const auto &k=t[tr.operands[1].first];
        if(k.kind!="Constant" || k.name!="-inf")return false;
        const auto &rr=nodes[n.operands[2].node];
        if(rr.kind!="Operation" || rr.name!="PtxRoundIntegral" || rr.type!="f32" || rr.operands.size()!=1 ||
           !rr.operands[0].conversion.empty())return false;
        static const std::regex modifier(R"(\.(rni|rzi|rmi|rpi)(\.|\s|$))");
        std::smatch found;
        if(!std::regex_search(rr.attributes,found,modifier))return false;
        const char c=found[1].str()[1];
        rounding=c=='n'?'n':c=='z'?'z':c=='m'?'m':'p';
        bound.assign(t.size(),invalid);inputs={invalid,invalid};bits=invalid;
        bound[t.size()-1]=root;
        return edge(tr.operands[0].first,tr.operands[0].second,n.operands[0]) &&
               edge(tr.operands[1].first,tr.operands[1].second,n.operands[1]) &&
               edge(tr.operands[2].first,tr.operands[2].second,Edge(rr.operands[0].node));
      };
      if(!edge(int(t.size())-1,"",Edge(root))) {
        rounding=0;
        if(!rounded_root())continue;
      }
      if(inputs[0]==invalid || (info->arity==2)!=(inputs[1]!=invalid))continue;
      return LibmMatch{info->function,inputs,rounding};
    }
    return std::nullopt;
  }
  const LibmMatch *libm(Id id) const {auto it=libm_matches.find(id);return it==libm_matches.end()?nullptr:&it->second;}
  // Complete binary32 log2 polynomial, including subnormal normalization,
  // exponent extraction, exact RN-FMA coefficients and exceptional guards.
  // Fixed-size pattern only: do not inspect the mathematical input's ancestors.
  static Id match_log2(const std::vector<RawNode>& nodes,Id root) {
    auto operation=[&](Id id,const char* name,const char* type,size_t arity,const char* attributes="") {
      if(id>=nodes.size())return false;
      const auto& n=nodes[id];return n.kind=="Operation" && n.name==name && n.type==type &&
        n.operands.size()==arity && n.attributes==attributes;
    };
    auto plain=[](const Edge& e,Id id) {return e.node==id && e.conversion.empty();};
    auto constant=[&](const Edge& e,const char* literal,const char* type="f32") {
      if(!e.conversion.empty() || e.node>=nodes.size())return false;
      const auto& n=nodes[e.node];return n.kind=="Constant" && n.type==type && n.name==literal &&
        n.operands.empty() && n.attributes.empty();
    };
    auto fma=[&](Id id) {return operation(id,"Fma","f32",3,"rounding=nearest-even") ||
      operation(id,"Fma","f32",3,"rounding=nearest-even ");};
    auto child=[&](const Edge& e,const char* name,const char* type,size_t arity,const char* attributes="") {
      return e.conversion.empty() && operation(e.node,name,type,arity,attributes);
    };
    if(!operation(root,"Select","f32",3))return invalid;
    const auto& zero=nodes[root].operands;
    if(!constant(zero[1],"-inf") || !child(zero[0],"Compare","pred",2,"predicate=eq") ||
       !child(zero[2],"Select","f32",3))return invalid;
    const auto& equality=nodes[zero[0].node].operands;Id normalized=equality[0].node;
    if(!plain(equality[0],normalized) || !constant(equality[1],"0") || !operation(normalized,"Select","f32",3))return invalid;
    const auto& normal=nodes[normalized].operands;Id input=normal[2].node,predicate=normal[0].node;
    if(input>=nodes.size() || nodes[input].type!="f32" || !plain(normal[2],input) ||
       !child(normal[0],"Compare","pred",2,"predicate=lt") || !child(normal[1],"Multiply","f32",2))return invalid;
    const auto& small=nodes[predicate].operands;const auto& scaled=nodes[normal[1].node].operands;
    if(!plain(small[0],input) || !constant(small[1],"0.000000000000000000000000000000000000011754943508222875079687365372222456778186655567720875215087517062784172594547271728515625") ||
       !plain(scaled[0],input) || !constant(scaled[1],"8388608"))return invalid;
    const auto& exceptional=nodes[zero[2].node].operands;
    if(!child(exceptional[0],"Compare","pred",2,"predicate=gt") ||
       !exceptional[1].conversion.empty() || !fma(exceptional[1].node) ||
       !child(exceptional[2],"Add","f32",2))return invalid;
    const auto& finite=nodes[exceptional[0].node].operands;
    if(finite[0].node!=normalized || finite[0].conversion!="Bitcast(f32 -> u32)" ||
       !constant(finite[1],"2139095039","u32"))return invalid;
    const auto& special=nodes[exceptional[1].node].operands;
    if(!plain(special[0],normalized) || !constant(special[1],"inf") || !constant(special[2],"inf"))return invalid;
    const auto& sum=nodes[exceptional[2].node].operands;
    if(!sum[0].conversion.empty() || !fma(sum[0].node) || !sum[1].conversion.empty() || !fma(sum[1].node))return invalid;
    const auto& exponent=nodes[sum[0].node].operands;Id masked=exponent[0].node;
    if(exponent[0].conversion!="Bitcast(b32 -> s32); Convert rounding=nearest-even (s32 -> f32)" ||
       !operation(masked,"BitAnd","b32",2) || !constant(exponent[1],"0.00000011920928955078125") ||
       !child(exponent[2],"Select","f32",3))return invalid;
    const auto& adjustment=nodes[exponent[2].node].operands;
    if(!plain(adjustment[0],predicate) || !constant(adjustment[1],"-23") || !constant(adjustment[2],"0"))return invalid;
    const auto& mask=nodes[masked].operands;
    if(mask[0].conversion!="Bitcast(s32 -> b32)" || !operation(mask[0].node,"Add","s32",2) ||
       !constant(mask[1],"4286578688","b32"))return invalid;
    const auto& biased=nodes[mask[0].node].operands;
    if(biased[0].node!=normalized || biased[0].conversion!="Bitcast(f32 -> s32)" ||
       !constant(biased[1],"-1060439283","s32"))return invalid;
    const auto& polynomial=nodes[sum[1].node].operands;Id delta=polynomial[0].node;
    if(!plain(polynomial[0],delta) || !operation(delta,"Add","f32",2) ||
       !constant(polynomial[1],"1.44269502162933349609375") || !child(polynomial[2],"Multiply","f32",2))return invalid;
    const auto& reduced=nodes[delta].operands;
    if(reduced[0].conversion!="Bitcast(s32 -> f32)" || !operation(reduced[0].node,"Subtract","s32",2) ||
       !constant(reduced[1],"-1"))return invalid;
    const auto& mantissa=nodes[reduced[0].node].operands;
    if(mantissa[0].node!=normalized || mantissa[0].conversion!="Bitcast(f32 -> s32)" ||
       mantissa[1].node!=masked || mantissa[1].conversion!="Bitcast(b32 -> s32)")return invalid;
    const auto& square=nodes[polynomial[2].node].operands;
    if(!plain(square[0],delta) || !child(square[1],"Multiply","f32",2))return invalid;
    const auto& product=nodes[square[1].node].operands;
    if(!plain(product[0],delta) || !product[1].conversion.empty())return invalid;
    static constexpr const char* coefficients[]={
      "0.097020141780376434326171875","-0.1684539318084716796875","0.1716887056827545166015625",
      "-0.17900948226451873779296875","0.205123722553253173828125","-0.24046532809734344482421875",
      "0.2885711491107940673828125","-0.3606741726398468017578125","0.480898201465606689453125",
      "-0.721347510814666748046875"};
    Id horner=product[1].node;
    for(unsigned i=9;i>1;--i) {
      if(!fma(horner))return invalid;const auto& step=nodes[horner].operands;
      if(!step[0].conversion.empty() || !plain(step[1],delta) || !constant(step[2],coefficients[i]))return invalid;
      horner=step[0].node;
    }
    if(!fma(horner))return invalid;const auto& first=nodes[horner].operands;
    if(!plain(first[0],delta) || !constant(first[1],coefficients[0]) || !constant(first[2],coefficients[1]))return invalid;
    return input;
  }
  // Complete binary32 log1pf of the CUDA math library, as nvcc expands log1pf (with and without
  // -ftz=true, which marks every RN-FMA and the zero test). For the input u and t = u + 1 (whose
  // rounding the scalar fold does not keep), e = (bits(t) - bits(0.75)) & 0xff800000 is the exponent
  // k of 1 + u in [0.75, 1.5)*2^k, shifted into the exponent field; f = fma(4*2^-k, 1/4, -1) + u*2^-k
  // with both scalings built by subtracting e from the bits; the result is k*RN32(ln 2) + f + f^2*P(f)
  // with the RN-FMA Horner polynomial P below. Guards: a u that is not below +inf as an unsigned word
  // (+inf, NaN or negative) gives fma(u, inf, inf) when its s32 word exceeds that of -1, and -0 when
  // u == 0. Fixed-size pattern only: do not inspect the mathematical input's ancestors.
  static Id match_log1p(const std::vector<RawNode>& nodes,Id root) {
    auto operation=[&](Id id,const char* name,const char* type,size_t arity,const char* attributes="") {
      if(id>=nodes.size())return false;
      const auto& n=nodes[id];return n.kind=="Operation" && n.name==name && n.type==type &&
        n.operands.size()==arity && n.attributes==attributes;
    };
    // Floating Add and Multiply carry no rounding in the scalar fold.
    auto arithmetic=[&](Id id,const char* name) {
      return operation(id,name,"f32",2) || operation(id,name,"f32",2,"ideal_arithmetic");
    };
    auto plain=[](const Edge& e,Id id) {return e.node==id && e.conversion.empty();};
    auto constant=[&](const Edge& e,const char* literal,const char* type="f32") {
      if(!e.conversion.empty() || e.node>=nodes.size())return false;
      const auto& n=nodes[e.node];return n.kind=="Constant" && n.type==type && n.name==literal &&
        n.operands.empty() && n.attributes.empty();
    };
    auto child=[&](const Edge& e,const char* name,const char* type,size_t arity,const char* attributes="") {
      return e.conversion.empty() && operation(e.node,name,type,arity,attributes);
    };
    if(!operation(root,"Select","f32",3))return invalid;
    const auto& finite=nodes[root].operands;Id result=finite[1].node;
    if(!finite[1].conversion.empty() || result>=nodes.size())return invalid;
    // Every RN-FMA of one expansion has the same spelling; ftz also marks the zero test.
    const std::string& rounding=nodes[result].attributes;
    const bool ftz=rounding=="rounding=nearest-even flush_to_zero " || rounding=="rounding=nearest-even flush_to_zero";
    if(!ftz && rounding!="rounding=nearest-even " && rounding!="rounding=nearest-even")return invalid;
    auto fma=[&](Id id) {return operation(id,"Fma","f32",3,rounding.c_str());};
    if(!fma(result) || !child(finite[0],"Compare","pred",2,"predicate=lt") || !child(finite[2],"Select","f32",3))return invalid;
    const auto& below=nodes[finite[0].node].operands;Id input=below[0].node;
    if(input>=nodes.size() || nodes[input].type!="f32" || below[0].conversion!="Bitcast(f32 -> u32)" ||
       !constant(below[1],"2139095040","u32"))return invalid;
    const auto& zero=nodes[finite[2].node].operands;
    if(!child(zero[0],"Compare","pred",2,ftz?"flush_to_zero predicate=eq":"predicate=eq") ||
       !constant(zero[1],"-0") || !child(zero[2],"Select","f32",3))return invalid;
    const auto& equality=nodes[zero[0].node].operands;
    if(!plain(equality[0],input) || !constant(equality[1],"0"))return invalid;
    const auto& special=nodes[zero[2].node].operands;
    if(!child(special[0],"Compare","pred",2,"predicate=gt") || !special[1].conversion.empty() ||
       !fma(special[1].node) || !plain(special[2],result))return invalid;
    const auto& order=nodes[special[0].node].operands;
    if(order[0].node!=input || order[0].conversion!="Bitcast(f32 -> s32)" ||
       !constant(order[1],"-1082130432","s32"))return invalid;
    const auto& infinite=nodes[special[1].node].operands;
    if(!plain(infinite[0],input) || !constant(infinite[1],"inf") || !constant(infinite[2],"inf"))return invalid;
    const auto& sum=nodes[result].operands;
    if(!sum[0].conversion.empty() || !arithmetic(sum[0].node,"Multiply") ||
       !constant(sum[1],"0.693147182464599609375") || !sum[2].conversion.empty() || !fma(sum[2].node))return invalid;
    const auto& exponent=nodes[sum[0].node].operands;Id field=exponent[0].node;
    if(exponent[0].conversion!="Bitcast(b32 -> s32); Convert rounding=nearest-even (s32 -> f32)" ||
       !operation(field,"BitAnd","b32",2) || !constant(exponent[1],"0.00000011920928955078125"))return invalid;
    const auto& tail=nodes[sum[2].node].operands;Id reduced=tail[1].node;
    if(!tail[0].conversion.empty() || !arithmetic(tail[0].node,"Multiply") || !plain(tail[1],reduced) ||
       !plain(tail[2],reduced) || !arithmetic(reduced,"Add"))return invalid;
    const auto& product=nodes[tail[0].node].operands;
    if(!plain(product[0],reduced) || !product[1].conversion.empty())return invalid;
    static constexpr const char* coefficients[]={
      "-0.0453486144542694091796875","0.10546888411045074462890625","-0.132297039031982421875",
      "0.14491446316242218017578125","-0.16641564667224884033203125","0.1998886764049530029296875",
      "-0.250001966953277587890625","0.333335101604461669921875","-0.5"};
    Id horner=product[1].node;
    for(unsigned i=8;i>1;--i) {
      if(!fma(horner))return invalid;const auto& step=nodes[horner].operands;
      if(!step[0].conversion.empty() || !plain(step[1],reduced) || !constant(step[2],coefficients[i]))return invalid;
      horner=step[0].node;
    }
    if(!fma(horner))return invalid;const auto& first=nodes[horner].operands;
    if(!plain(first[0],reduced) || !constant(first[1],coefficients[0]) || !constant(first[2],coefficients[1]))return invalid;
    const auto& parts=nodes[reduced].operands;
    if(!parts[0].conversion.empty() || !fma(parts[0].node) || parts[1].conversion!="Bitcast(s32 -> f32)" ||
       !operation(parts[1].node,"Subtract","s32",2))return invalid;
    const auto& shifted=nodes[parts[0].node].operands;
    if(shifted[0].conversion!="Bitcast(s32 -> f32)" || !operation(shifted[0].node,"Subtract","s32",2) ||
       !constant(shifted[1],"0.25") || !constant(shifted[2],"-1"))return invalid;
    const auto& four=nodes[shifted[0].node].operands;
    if(!constant(four[0],"1082130432","s32") || four[1].node!=field || four[1].conversion!="Bitcast(b32 -> s32)")return invalid;
    const auto& scaled=nodes[parts[1].node].operands;
    if(scaled[0].node!=input || scaled[0].conversion!="Bitcast(f32 -> s32)" ||
       scaled[1].node!=field || scaled[1].conversion!="Bitcast(b32 -> s32)")return invalid;
    const auto& mask=nodes[field].operands;
    if(mask[0].conversion!="Bitcast(s32 -> b32)" || !operation(mask[0].node,"Add","s32",2) ||
       !constant(mask[1],"4286578688","b32"))return invalid;
    const auto& offset=nodes[mask[0].node].operands;
    if(offset[0].conversion!="Bitcast(f32 -> s32)" || !arithmetic(offset[0].node,"Add") ||
       !constant(offset[1],"-1061158912","s32"))return invalid;
    const auto& successor=nodes[offset[0].node].operands;
    if(!plain(successor[0],input) || !constant(successor[1],"1"))return invalid;
    return input;
  }
  Id log1p_input(Id id) const {return id<log1p_source.size()?log1p_source[id]:invalid;}
  Id log2_input(Id id) const {return id<log2_source.size()?log2_source[id]:invalid;}
  bool is_rounding(Id id) const {return id<rounded.size() && rounded[id];}
  bool is_power(Id id) const {return id<power_source.size() && power_source[id]!=invalid;}
  Id lower_rounding(Arena &a,const std::vector<Id> &args) const {
    // At C=12582913 binary32 spacing is exactly one. The exact FMA result
    // C+252*s is in [C,C+252], so rounding toward -infinity equals C+floor(252*s).
    Id product=a.mul({args.at(0),args.at(1)});
    if(!a.nodes[product].facts.finite)throw Unsupported("FP exponent idiom requires finite saturated input");
    Id integral=a.floor_value(product,std::pair(Q(0),Q(252)));
    return a.add({a.constant(12582913),integral});
  }
};
// Rule (one form of tanh): the exact hyperbolic tangent of a finite real u is written in its
// logistic form tanh(u) = 2 / (1 + exp(-2u)) - 1 (tanh(u) = (1 - exp(-2u)) / (1 + exp(-2u))), so the PTX
// tanh.approx (tanh under ideal_real), a tanhf expansion, aten.tanh and references that spell
// tanh or the sigmoid through exp meet in one form: the sigmoid 0.5 + 0.5 tanh(z / 2) is 1 / (1 + exp(-z)).
// A tanh of a value not proved finite keeps its own node. Exact. O(1).
inline Id ideal_tanh(Arena &a, Id u) {
  if (!a.nodes[u].facts.finite) return a.intern("tanh", {u}, {}, "", {false, false, false});
  ++a.stats["ideal_tanh_logistic_forms"];
  const Id logistic = a.divide(a.constant(2), a.add({a.one, a.exp(a.mul({a.constant(-2), u}))}));
  return a.sub(logistic, a.one);
}

// The ideal function a recognized math library expansion denotes (FloatingIdiomPlan::match_libm), built as
// the reference's own operation of that name is (Importer::make): erf and asin as exact function nodes (asin
// finite on an argument proved inside [-1, 1]), tanh in its logistic form (ideal_tanh), log1p(u) = log(1 + u)
// for u >= 0 (the log1pf main path, as in the log1pf idiom), log, log2 and rsqrt of a positive argument
// (Arena::logarithm, the reciprocalsqrt node) and pow as Arena::power. None for another function or argument (the expansion is then imported node by node). O(1).
inline std::optional<Id> ideal_libm_function(Arena &a, const std::string &function, const std::vector<Id> &x) {
  if (x.empty()) return std::nullopt;
  const bool finite = a.nodes[x[0]].facts.finite;
  if (function == "erf") return a.intern(function, {x[0]}, {}, "", {finite, false, false});
  if (function == "tanh") return ideal_tanh(a, x[0]);
  if (function == "asin") {
    const auto &b = a.nodes[x[0]].bounds;
    return a.intern("asin", {x[0]}, {}, "", {finite && b && b->first >= -1 && b->second <= 1, false, false});
  }
  if (function == "log1p" && a.nodes[x[0]].facts.nn) return a.logarithm(a.add({a.one, x[0]}));
  // logf, log2f and frsqrt_rn: their main paths only, for a finite positive argument (the log2 idiom's
  // contract); a zero, negative or unproved argument keeps the node-by-node import.
  const bool positive = finite && a.nodes[x[0]].facts.pos;
  // Rule (partial logarithm): an argument not proved finite and positive (e.g. a softmax
  // denominator whose terms an input mask may all remove) gives the partial real logarithm (Arena::logarithm keeps
  // it undefined unless its argument is proved positive): every equality is then proved only where the argument
  // is positive, where the main path is the function, and total definedness stays unproved; the guard paths
  // (zero, negative, NaN) are never given a value. Exact under the same contract. O(1).
  if (function == "log") return a.logarithm(x[0]);
  if (function == "log2") return a.logarithm(x[0], true);
  if (function == "rsqrt" && positive) return a.intern("reciprocalsqrt", {x[0]}, {}, "", {true, true, true});
  if (function == "pow" && x.size() == 2) return a.power(x[0], x[1]);
  return std::nullopt;
}

// The recorded expansions (extracted from the raw scalar-fold nodes of kernels compiled with the CUDA 13
// math library and libdevice). Parsed once.
inline const FloatingIdiomPlan::LibmTemplate libm_template_table[] = {
#include "libm_templates.inc"
};
inline auto FloatingIdiomPlan::libm_templates() -> const std::vector<std::pair<const LibmTemplate*,std::vector<TemplateNode>>> & {
  static const auto parsed=[] {
    std::vector<std::pair<const LibmTemplate*,std::vector<TemplateNode>>> all;
    for(const auto &info:libm_template_table) {
      std::vector<TemplateNode> t;
      std::stringstream lines(info.text);
      for(std::string line;std::getline(lines,line);) {
        if(line.empty())continue;
        std::vector<std::string> f;size_t start=0;
        for(int k=0;k<4;++k){size_t bar=line.find('|',start);f.push_back(line.substr(start,bar-start));start=bar+1;}
        TemplateNode node{f[0],f[1],f[2],f[3],{}};
        std::stringstream ops(line.substr(start));
        for(std::string op;std::getline(ops,op,'`');) {
          if(op.empty())continue;
          const size_t eq=op.find('=');
          const std::string ref=op.substr(0,eq),conversion=eq==std::string::npos?"":op.substr(eq+1);
          int r;
          if(ref=="$0")r=-1;else if(ref=="$1")r=-2;else if(ref=="$b")r=-3;else r=std::stoi(ref.substr(1));
          node.operands.emplace_back(r,conversion);
        }
        t.push_back(std::move(node));
      }
      all.emplace_back(&info,std::move(t));
    }
    return all;
  }();
  return parsed;
}
} // namespace rg
