#pragma once

#include "sentryward/value_ir/operations.h"
#include <memory>
#include <string_view>

namespace sentryward::value_ir {

// Opaque 128-bit response to an unsuccessful PTX cluster cancellation request.
// Its cancellation predicate is false; its payload is not an integer zero.
class FailedClcResponseOp final : public TypedOperation {
public:
  FailedClcResponseOp();
  std::string_view name() const noexcept override { return "FailedClcResponse"; }
  void validateOperands(std::span<const ValueType>) const override;
  void printAttributes(std::ostream&) const override;
};

// A value whose bits this IR does not determine: the content PTX leaves
// unspecified to the model, such as a tensor map after a field edit (the
// CUtensorMap byte layout is opaque) or a register read before its first
// assignment (PTX gives it no value). It names its producer. No evaluator gives
// it a value, so anything computed from it stays unresolved.
class OpaqueValueOp final : public TypedOperation {
public:
  OpaqueValueOp(ValueType type, std::string provenance);
  std::string_view name() const noexcept override { return "OpaqueValue"; }
  [[nodiscard]] const std::string& provenance() const noexcept { return provenance_; }
  void validateOperands(std::span<const ValueType>) const override;
  void printAttributes(std::ostream&) const override;
  // An undefined shfl.sync result (a source lane inactive or outside membermask) starts its provenance
  // with this text; a projection that reaches one reports undefined_shuffle_result_dependence.
  static constexpr std::string_view kUndefinedShuffleResult = "undefined shfl.sync result";
  [[nodiscard]] bool undefinedShuffleResult() const noexcept { return provenance_.starts_with(kUndefinedShuffleResult); }
private:
  std::string provenance_;
};

// PTX-specific scalar operations whose semantics cannot be expressed by the
// portable arithmetic primitives without losing instruction information.
// An evaluator can dispatch on this public enum and inspect typed attributes;
// there is no arbitrary operation-name or caller-supplied signature escape.
enum class PtxScalarOpcode {
  AddCarry, SubtractCarry, MultiplyAdd, MultiplyAddCarry,
  SetPredicate, SetValue, SelectSign, AddressSpaceConvert, ClusterSharedAddress,
  BitReverse, BitFind, CountLeadingZeros, PopulationCount, BitExtract, BitInsert,
  BytePermute, Logic3, FunnelShift, CopySign, LogicalNot, TestPredicate,
  Sin, Cos, Log2, Exp2, Reciprocal, Sqrt, ReciprocalSqrt, Tanh,
  // cvt.{rni,rzi,rmi,rpi} of a floating value to its own type: the integral value rounded to
  // nearest even, toward zero, toward -inf or toward +inf (PTX ISA, cvt). One rounding modifier.
  RoundIntegral
};

// The floating-point math opcodes: sin, cos, lg2, ex2, rcp, sqrt, rsqrt, tanh and the
// integral rounding of a floating value. Every enumerator is listed, so that a new one has to
// be classified here.
constexpr bool isFloatingMath(PtxScalarOpcode opcode) {
  switch (opcode) {
    case PtxScalarOpcode::Sin: case PtxScalarOpcode::Cos: case PtxScalarOpcode::Log2:
    case PtxScalarOpcode::Exp2: case PtxScalarOpcode::Reciprocal: case PtxScalarOpcode::Sqrt:
    case PtxScalarOpcode::ReciprocalSqrt: case PtxScalarOpcode::Tanh: case PtxScalarOpcode::RoundIntegral:
      return true;
    case PtxScalarOpcode::AddCarry: case PtxScalarOpcode::SubtractCarry: case PtxScalarOpcode::MultiplyAdd:
    case PtxScalarOpcode::MultiplyAddCarry: case PtxScalarOpcode::SetPredicate: case PtxScalarOpcode::SetValue:
    case PtxScalarOpcode::SelectSign: case PtxScalarOpcode::AddressSpaceConvert:
    case PtxScalarOpcode::ClusterSharedAddress: case PtxScalarOpcode::BitReverse: case PtxScalarOpcode::BitFind:
    case PtxScalarOpcode::CountLeadingZeros: case PtxScalarOpcode::PopulationCount:
    case PtxScalarOpcode::BitExtract: case PtxScalarOpcode::BitInsert: case PtxScalarOpcode::BytePermute:
    case PtxScalarOpcode::Logic3: case PtxScalarOpcode::FunnelShift: case PtxScalarOpcode::CopySign:
    case PtxScalarOpcode::LogicalNot: case PtxScalarOpcode::TestPredicate:
      return false;
  }
  return false;
}

struct PtxScalarAttributes final {
  std::vector<std::string> modifiers;
  bool carry_in = false;
  bool carry_out = false;
};

class PtxScalarOp final : public TypedOperation {
public:
  PtxScalarOp(PtxScalarOpcode opcode, ValueType source_type,
              std::vector<ValueType> results, PtxScalarAttributes attributes = {});
  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] PtxScalarOpcode opcode() const noexcept { return opcode_; }
  [[nodiscard]] const ValueType &sourceType() const noexcept { return source_type_; }
  [[nodiscard]] const PtxScalarAttributes &attributes() const noexcept { return attributes_; }
  void validateOperands(std::span<const ValueType>) const override;
  void printAttributes(std::ostream &) const override;
private:
  PtxScalarOpcode opcode_;
  ValueType source_type_;
  PtxScalarAttributes attributes_;
};

// A scalar arithmetic operation: unary, binary, fma, compare, select, ideal exp2 or a PTX
// scalar instruction.
inline bool isScalarArithmetic(const Operation& op) {
  return dynamic_cast<const UnaryOp*>(&op) || dynamic_cast<const BinaryOp*>(&op) ||
      dynamic_cast<const FmaOp*>(&op) || dynamic_cast<const CompareOp*>(&op) ||
      dynamic_cast<const SelectOp*>(&op) || dynamic_cast<const IdealExp2Op*>(&op) ||
      dynamic_cast<const PtxScalarOp*>(&op);
}

} // namespace sentryward::value_ir
