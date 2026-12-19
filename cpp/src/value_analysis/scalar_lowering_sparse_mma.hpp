#pragma once
#include "scalar_fold_lowering_impl.hpp"

namespace sentryward::value_analysis {
namespace {

// Sparse tcgen05.mma.sp metadata index values (PTX ISA 9.7.18.10.9, Sparse Matrices), by kind:
// - 9.7.18.10.9.1, .kind::tf32 (1:2): one 4-bit index per two-wide chunk; "The only meaningful
//   values of the index are" 0b1110 and 0b0100, "Rest of the values result in undefined behavior";
// - 9.7.18.10.9.2 (.kind::f16, f8f6f4, mxf8f6f4, i8, ti16) and 9.7.18.10.9.3 (mxf4, mxf4nvf4),
//   2:4: the seven values of kSparseMetadataMeaningful.
// An empty list: the kind is not decided (checkSparseMetadata leaves validity unproven). O(1).
inline auto ScalarFoldLowering::sparseMetadataValues(const std::string& kind) -> std::vector<unsigned> {
  if(kind=="tf32")return {0b1110,0b0100};
  if(kind=="f16" || kind=="f8f6f4" || kind=="mxf8f6f4" || kind=="i8" || kind=="ti16" ||
     kind=="mxf4" || kind=="mxf4nvf4")
    return {kSparseMetadataMeaningful.begin(),kSparseMetadataMeaningful.end()};
  return {};
}

// The witness wording of 9.7.18.10.9.1 (.kind::tf32), which names the other values undefined.
inline auto ScalarFoldLowering::sparseTf32MetadataWording(UndefinedBehaviorWitness& w) -> void {
  w.isa_section="9.7.18.10.9.1 Sparse tcgen05.mma.sp with .kind::tf32";
  w.isa_wording="undefined";
  w.condition="\"The only meaningful values of the index are: 0b1110, 0b0100. Rest of the values result in undefined behavior.\"";
}

// The bits of a bit-like scalar value that are the same in every instance it can take, as
// (value, mask of fixed bits): a known value fixes all bits; integer conversions keep the source's
// fixed bits (truncation keeps the low ones, zero extension fixes the new high bits, sign
// extension fixes them only with a fixed sign bit); BitAnd / BitOr / BitXor and shifts by a known
// amount propagate fixed bits bit-wise (x & 0 = 0 and x | 1 = 1 whatever x is); a low-half
// multiplication by a known power of two 2^s is the shift by s; an addition modulo 2^width fixes
// the bits whose operand bits and incoming carry are all fixed (the carry bounds of the sums of the
// smallest and of the largest operand values, as LLVM's KnownBits::computeForAddSub). Anything else
// fixes nothing. Exact (each rule holds for every value of the unfixed bits). O(nodes within depth 24).
inline auto ScalarFoldLowering::knownBitsOf(v::Value x,unsigned depth) const -> std::pair<std::uint64_t,std::uint64_t> {
  const auto ones=[](std::uint32_t w)->std::uint64_t{return w>=64?~std::uint64_t{0}:((std::uint64_t{1}<<w)-1);};
  if(depth>24)return {0,0};
  x=input.resolve(x);
  const auto& type=input.type(x);
  if(!type.isScalar() || !type.element().isBitLike() || type.element().width()>64)return {0,0};
  const auto width=type.element().width();
  const auto all=ones(width);
  if(const auto value=known(x))return {std::uint64_t(*value)&all,all};
  if(x.conversion()) {
    const auto& conversion=*x.conversion();
    const auto& source=input.type(conversion.source);
    if(!source.isScalar() || !source.element().isBitLike() || source.element().width()>64)return {0,0};
    if(conversion.spec->kind==v::TypeConversionKind::Convert && conversion.spec->attributes!=v::ConversionAttributes{})
      return {0,0};
    const auto [value,fixed]=knownBitsOf(conversion.source,depth+1);
    const auto from=source.element().width();
    if(from>=width)return {value&all,fixed&all};
    const auto high=all&~ones(from);
    if(source.element().kind()!=v::ElementKind::SignedInteger || conversion.spec->kind==v::TypeConversionKind::Bitcast)
      return {value,fixed|high};
    if(!((fixed>>(from-1))&1))return {value,fixed};
    return {((value>>(from-1))&1)?(value|high):value,fixed|high};
  }
  const auto* binary=dynamic_cast<const v::BinaryOp*>(&input.definingNode(x).operation());
  if(!binary)return {0,0};
  const auto operands=input.instanceOperands(x);
  if(operands.size()!=2)return {0,0};
  const auto [a,af]=knownBitsOf(operands[0],depth+1);
  const auto [b,bf]=knownBitsOf(operands[1],depth+1);
  const auto shift_width=input.type(operands[1]).element().width();
  const bool shift_known=shift_width<=64 && bf==ones(shift_width) && b<width;
  const auto power=[&](std::uint64_t value,std::uint64_t fixed,std::uint32_t w)->std::optional<std::uint64_t> {
    if(w>64 || fixed!=ones(w) || !value || (value&(value-1)))return {};
    const auto shift=std::uint64_t(std::countr_zero(value));
    return shift<width?std::optional(shift):std::nullopt;
  };
  switch(binary->opcode()) {
    case v::BinaryOpcode::Add: {
      if(binary->attributes().saturate ||
         input.type(operands[0]).element().width()!=width || shift_width!=width)return {0,0};
      const std::uint64_t a_one=a&af,a_zero=~a&af&all,b_one=b&bf,b_zero=~b&bf&all;
      const std::uint64_t sum_max=((~a_zero&all)+(~b_zero&all))&all,sum_min=(a_one+b_one)&all;
      const std::uint64_t carry_zero=~(sum_max^a_zero^b_zero)&all,carry_one=(sum_min^a_one^b_one)&all;
      const std::uint64_t fixed=(af&bf&(carry_zero|carry_one))&all;
      return {sum_min&fixed,fixed};
    }
    case v::BinaryOpcode::Multiply: {
      if(binary->attributes().saturate || binary->attributes().multiply_mode!=v::IntegerMultiplyMode::Low ||
         input.type(operands[0]).element().width()!=width || shift_width!=width)return {0,0};
      auto [x,xf]=std::pair{a,af};auto shift=power(b,bf,shift_width);
      if(!shift){shift=power(a,af,width);x=b;xf=bf;}
      if(!shift)return {0,0};
      return {(x<<*shift)&all,((xf<<*shift)|ones(std::uint32_t(*shift)))&all};
    }
    case v::BinaryOpcode::BitAnd: {
      const std::uint64_t fixed=((af&bf)|(af&~a)|(bf&~b))&all;return {a&b&fixed,fixed};
    }
    case v::BinaryOpcode::BitOr: {
      const std::uint64_t fixed=((af&bf)|(af&a)|(bf&b))&all;return {(a|b)&fixed,fixed};
    }
    case v::BinaryOpcode::BitXor: {
      const std::uint64_t fixed=af&bf&all;return {(a^b)&fixed,fixed};
    }
    case v::BinaryOpcode::ShiftLeft:
      if(!shift_known)return {0,0};
      return {(a<<b)&all,((af<<b)|ones(std::uint32_t(b)))&all};
    case v::BinaryOpcode::ShiftRight:
      if(!shift_known || type.element().kind()==v::ElementKind::SignedInteger)return {0,0};
      return {(a&af)>>b,((af&all)>>b)|(all&~(all>>b))};
    default:return {0,0};
  }
}

// A short description of where a value comes from (its operation and its operands' operations),
// for a refusal message. O(operands).
inline auto ScalarFoldLowering::bitsOrigin(v::Value x) const -> std::string {
  x=input.resolve(x);
  if(x.conversion())return "conversion of "+bitsOrigin(x.conversion()->source);
  const auto& node=input.definingNode(x);
  std::string out(node.operation().name());
  out+="(";
  bool first=true;
  for(const auto& operand:input.instanceOperands(x)) {
    const auto o=input.resolve(operand);
    out+=(first?"":", ")+std::string(o.conversion()?"conversion":input.definingNode(o).operation().name());
    first=false;
  }
  return out+")";
}

// Sparse MMA arithmetic for .kind::tf32, PTX ISA 9.7.18.10.9.1 (1:2), M = 128, cta_group::1.
// A is stored compressed (M x K/2 elements): row m's two-wide logical chunk c (K columns 2c and
// 2c + 1) holds one stored element A_c[m][c], and the chunk's 4-bit metadata index places it at
// position (index & 3) >> 1 (0b0100 -> 0, 0b1110 -> 1, the only values the section defines).
// D[m][n] = sum over the K logical columns k of A_dense[m][k] B[n][k] (+ D), where A_dense[m][k]
// is A_c[m][k / 2] when k % 2 is the chunk's position and 0 otherwise:
//   term_k = Select(position(m, k / 2) == k % 2, A_c[m][k / 2], 0) x B[n][k].
// checkSparseMetadata proved, before any output, that every field holds 0b0100 or 0b1110, so in
// each chunk exactly one of its two terms selects the stored element and the other is 0 x b = 0:
// the K terms sum to the ISA's product (exact on the ideal reals, the tf32 operands being the
// real values of their f32 sources).
// Field placement (Figure 290, M = 128 / 256), in the lane rows of TcgenMma's metadata matrix
// (4 bytes per lane, the selector's column already chosen by the footprint; bits 4j..4j+3 of a
// lane's word are field j): in each 32-lane block, row q's chunk c is field 4 ((q / 8) % 2) + c % 4
// of lane 16 (q / 16) + 8 (c / 4) + q % 8. The figure shows lanes 0-31; lane block b holds rows
// 32 b .. 32 b + 31 the same way (one row per data-path lane, as the D layout of M = 128).
// Refused (scalar_fold_mma_variant / _flags; a refusal proves nothing): the 2:4 kinds (f16,
// f8f6f4, i8, ...), cta_group::2, M != 128, scale-input-d, saturate and negate.
// Iteration domain: the K logical columns of one output (K = 16 per MMA), each one singleton term
// submitted to the incremental builder the dense singletons use; O(1) projections per term (the
// metadata byte, the A and B elements).
inline auto ScalarFoldLowering::sparseMma(v::Value value,const Offset& index,const v::TcgenMmaAttributes& attr) -> s::Ref {
  const auto args=input.instanceOperands(value);
  const auto& dst=input.type(value);
  std::string kind;bool pair=false;
  for(const auto& mod:attr.modifiers) {
    if(mod.starts_with("kind::"))kind=mod.substr(6);
    if(mod=="cta_group::2")pair=true;
  }
  const auto refuse=[&](const std::string& why) {
    fail("scalar_fold_mma_variant","sparse MMA arithmetic (ISA metadata placement) is not lowered: "+why);
  };
  if(kind!="tf32")refuse("kind::"+kind);
  if(attr.scaled || attr.scale_input_d)refuse("scale-input-d");
  if(pair)refuse("cta_group::2");
  if(!dst.hasStaticShape() || dst.shape().size()!=2)
    fail("scalar_fold_parameterized_mma","MMA result shape is not a fixed rank-two matrix");
  // Bits 0-1 (sparsity selector) only move the metadata column, which the metadata operand's
  // footprint already applied per instance (TcgenMma / DecodeSparseMetadataFootprint); every
  // other descriptor bit must be fixed (CUTLASS computes the selector per k-block at run time).
  const auto [desc_value,desc_known]=knownBitsOf(args.at(2));
  const std::uint64_t layout=UINT32_MAX & ~3ULL;
  if((desc_known&layout)!=layout)
    fail("scalar_fold_mma_descriptor","sparse MMA instruction descriptor bits other than the selector are not fixed ("+
        bitsOrigin(args.at(2))+")");
  const auto bits=desc_value&layout;
  // Bit 2 is the sparsity flag; bit 3 (saturate) and bits 13-14 (negate) are not lowered here.
  if(bits&((1ULL<<3)|(1ULL<<13)|(1ULL<<14)))
    fail("scalar_fold_mma_flags","sparse MMA saturation or negation flags are not lowered");
  const auto d=value_ir::DecodeMmaDescriptor(kind,bits);
  if(!d.sparse || d.m!=128 || d.d_element_bits!=32 || d.a_element_bits!=32 || d.b_element_bits!=32)
    refuse("M = 128 with 32-bit tf32 operands and an f32 accumulator only");
  // A tf32 operand is the real value of its f32 source element.
  const auto type=v::ElementType::floating(32);
  const std::uint64_t K=d.k,stored_k=K/2;
  const auto metadata_index=3u+unsigned(attr.accumulate);
  if(metadata_index>=args.size())refuse("no metadata operand");
  const auto shaped=[&](v::Value operand,std::vector<std::uint64_t> shape,unsigned bytes) {
    const auto& t=input.type(operand);
    return t.hasStaticShape() && std::ranges::equal(t.shape(),shape) && t.element().width()==8*bytes;
  };
  if(!shaped(args[0],{d.m,stored_k},4) || !shaped(args[1],{d.n,K},4) || !shaped(args[metadata_index],{d.m,4},1) ||
     !std::ranges::equal(dst.shape(),std::vector<std::uint64_t>{d.m,d.n}))
    fail("scalar_fold_mma_shape","sparse MMA operand shapes disagree with the descriptor");
  const auto row=quotient(index,d.n),col=remainder(index,d.n);
  auto [rl,rh]=bounds(row);if(rl<0 || std::uint64_t(rh)>=d.m)fail("scalar_fold_invalid_index","MMA output row exceeds shape");
  auto& progress=resumeReduction([&]{return attr.accumulate?
      project(args.at(3),times(index,integer(4)),type):result.graph.constant("f32","0");});
  ReductionRequests requests(requested,progress);
  auto sum=keys.at(progress.accumulator_key);
  const auto level=static_cast<unsigned>(domains.size());
  const auto zero=result.graph.constant("f32","0");
  // Row `row`'s lane block, its lane within the 16-lane half for chunks 0-3, and the byte of its
  // fields within that lane's word (Figure 290).
  const auto q=remainder(row,32);
  const auto lane=plus(plus(times(quotient(row,32),integer(32)),times(quotient(q,16),integer(16))),remainder(q,8));
  const auto half=times(remainder(quotient(q,8),2),integer(2));
  for(std::uint64_t k=progress.next;k<K;++k) {
    domains.resize(level);
    const auto c=k/2,p=k%2;
    const auto at=plus(plus(times(plus(lane,Offset(integer(8*(c/4)))),integer(4)),half),Offset(integer((c%4)/2)));
    const auto field=emitOperation("ExtractBits","u32",{project(args[metadata_index],at,v::ElementType::bit(8)),
        result.graph.constant("u64",std::to_string(4*(c%2)))},"width=4");
    const auto position=emitOperation("ExtractBits","u32",{field,result.graph.constant("u64","1")},"width=1");
    const auto chosen=emitOperation("Compare","pred",{position,result.graph.constant("u32",std::to_string(p))},
        "predicate=eq");
    auto av=project(args[0],times(plus(times(row,integer(stored_k)),Offset(integer(c))),integer(4)),type);
    auto bv=project(args[1],times(plus(times(col,integer(K)),Offset(integer(k))),integer(4)),type);
    av=result.graph.convert(av,"f32",mmaWidening(type));
    bv=result.graph.convert(bv,"f32",mmaWidening(type));
    const auto placed=emitOperation("Select","f32",{chosen,av,zero});
    auto body=emitOperation("Multiply","f32",{placed,bv},mmaProductAttributes(type));
    domains.resize(level);
    sum=reductions.append(s::Reducer::Sum,sum,body,"f32",level);
    result.graph.markInstruction(sum,s::instruction_mode::synthesized);
    commitReduction(progress,k+1,sum);checkBudget();
  }
  return cast(sum,dst.element());
}

} // namespace
} // namespace sentryward::value_analysis
