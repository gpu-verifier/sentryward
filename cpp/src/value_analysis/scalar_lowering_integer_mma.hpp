#pragma once
#include "scalar_fold_lowering_impl.hpp"

namespace sentryward::value_analysis {
namespace {

// tcgen05.mma .kind::i8 in the scalar fold (PTX ISA, tcgen05.mma, Instruction descriptor for
// .kind::i8): A and B are 8-bit integers, unsigned for type code 0 and signed for 1 (descriptor
// bits 7-9 for A, 10-12 for B, decoded by DecodeMmaDescriptor), and D is .s32 (bits 4-5 = 2):
// D = A x B (+ D), each product term the integer product of the two elements, accumulated in
// 32-bit integer arithmetic. The rules:
// - the operand types are u8/s8 and the accumulator s32 (the warp-level integer MMA's types,
//   ScalarFoldLowering::warpMma), so each element widens exactly to s32 (sign or zero extension, "Convert")
//   and each term is the s32 product (|a b| <= 2^14 for s8 x s8, 2^16 for u8 x u8: exact);
// - the sum is the s32 Sum of the terms: the importer keeps an integer Sum fold only while its
//   range (initial + count x term bounds) lies inside s32 (integer_fold_range_not_proven
//   otherwise), where the sum of exact integers is the exact sum; integer adds outside a fold
//   are the residue modulo 2^32 (Importer::make, signed_word), as the hardware accumulates;
// - negate A / negate B (bits 13 and 14) are defined for the floating kinds only, and the
//   saturate flag (bit 3) clamps the s32 result: both are refused here (bit 3 already is, with
//   the sparsity bits, before the kind check), as is scale-input-d (f16 and tf32 only).
// Exact: the terms and the in-range sum are the integers the hardware computes; a refusal
// proves nothing. O(1) per MMA value; the iteration domain (the K terms per output) is the
// other kinds'.
inline auto ScalarFoldLowering::integerMmaTypes(const value_ir::MmaDescriptor& descriptor,v::ElementType& a,
    v::ElementType& b,v::ElementType& d) -> void {
  if(descriptor.negate_a || descriptor.negate_b)
    fail("scalar_fold_mma_flags","negate A/B is not defined for MMA kind::i8");
  const auto element=[](std::uint64_t code) {
    return code ? v::ElementType::signedInteger(8) : v::ElementType::unsignedInteger(8);
  };
  a=element(descriptor.a_format);b=element(descriptor.b_format);
  d=v::ElementType::signedInteger(32);
}

// The widening of an MMA operand element to the accumulator type d: an integer element is
// sign- or zero-extended ("Convert"), a floating one is read as its real value
// ("NumericInterpretation"), as in ScalarFoldLowering::warpMma. O(1).
inline auto ScalarFoldLowering::mmaWidening(const v::ElementType& d) -> const char* {
  return d.isInteger()?"Convert":"NumericInterpretation";
}

// The attributes of an MMA product term of type d: none for the integer product (the s32
// multiply, modulo 2^32, exact here), the ideal-real product otherwise (ScalarFoldLowering::warpMma). O(1).
inline auto ScalarFoldLowering::mmaProductAttributes(const v::ElementType& d) -> std::string {
  return d.isInteger()?std::string():std::string("ideal_arithmetic");
}

} // namespace
} // namespace sentryward::value_analysis
