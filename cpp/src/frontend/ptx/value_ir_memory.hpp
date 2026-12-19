#pragma once
#include "value_ir_impl.hpp"
#include "sentryward/value_analysis/memory_elimination.h"

namespace sentryward::frontend::ptx {
namespace {
// Rule (parameter symbol register): `mov.b64 %rd, param` gives %rd the param-space symbol
// constant (Operand: a ConstantOp whose pointer names space "param"); a later ld.param [%rd+c]
// reads field c of that parameter, exactly as when the executor's facts give %rd the
// ParameterPointer {param, 0}. Only that constant itself (behind bit reinterpretations) is
// accepted; arithmetic on it is left to the facts. O(1) per parameter load.
std::optional<std::string> ValueTemplateExtractor::ParameterSymbolRegister(const std::string& name) {
  const auto found = registers_.find(Resolve(name, instruction_->scope));
  if (found == registers_.end() || found->second.missing_definition || found->second.unassigned ||
      !found->second.components.empty())
    return std::nullopt;
  auto value = found->second.value;
  for (int depth = 0; depth < 4; ++depth) {
    if (!value.isBare()) return std::nullopt;
    if (!dynamic_cast<const v::BitcastOp*>(&graph_.definingNode(value).operation())) break;
    const auto operands = graph_.instance(value).operands;
    if (operands.size() != 1) return std::nullopt;
    value = operands[0];
  }
  if (!value.isBare()) return std::nullopt;
  const auto* constant = dynamic_cast<const v::ConstantOp*>(&graph_.definingNode(value).operation());
  if (!constant || !constant->pointer() || constant->pointer()->addressing != "param") return std::nullopt;
  const auto& literal = constant->literal();
  if (std::none_of(function_.parameters.begin(), function_.parameters.end(),
                   [&](const auto& declared) { return declared.name == literal; }))
    return std::nullopt;
  return literal;
}

// The shared window read's index walk (Memory, rule "shared window read"): (X & mask) lies in [lo, hi],
// and the low `zeros` bits of X are zero. Over bit patterns, for every thread (a lane-generic walk of
// the template: a thread-selected value is its source's). Each rule is exact for its operation: max,
// min and select return one of their operands; a conversion between integers keeps the low bits
// (zero-extends an unsigned source); or of a value with no bit under the mask is the other value;
// a | b <= a + b; shifts move the mask; add, multiply and multiply-add are bounded only when they
// cannot wrap. Anything else: unknown. Base walk (memo null): at most kWindowIndexVisits nodes, depth
// 64, no memo. The wider walk (value sets of computed indexes; memo non-null, only after the base
// walk's window failed) adds: not and xor with a constant under a mask of low bits, mul.wide of
// unsigned operands, a thread forward as the union over all its instances' operands, a ld.local slot
// as the union of the stores of this path that may have written it, and a memo per (node, result,
// mask), so each node is walked once per mask (at most kWideIndexVisits).
ValueTemplateExtractor::WindowIndexBits ValueTemplateExtractor::WindowIndexRange(
    v::Value value, std::uint64_t mask, unsigned depth, unsigned& visits, WindowIndexMemo* memo) {
  static constexpr unsigned kWindowIndexVisits = 4096, kWideIndexVisits = 65536, kWideIndexDepth = 4096;
  const bool keyed = memo && value.isBare();
  const std::tuple<std::size_t, std::size_t, std::uint64_t> key{value.nodeId(), value.resultIndex(), mask};
  if (keyed)
    if (const auto found = memo->find(key); found != memo->end()) return found->second;
  const auto bits = [&]() -> WindowIndexBits {
      const auto& value_type = graph_.type(value);
      if (!value_type.isScalar() || !(value_type.element().isInteger() || value_type.element().kind() == v::ElementKind::Bit))
        return {0, mask, 0};
      const auto width = static_cast<unsigned>(value_type.bitSize());
      if (width == 0 || width > 64) return {0, mask, 0};
      const std::uint64_t full = width == 64 ? UINT64_MAX : (std::uint64_t{1} << width) - 1;
      mask &= full;
      const WindowIndexBits unknown{0, mask, 0};
      // The wider walk (memo): no bit under an empty mask is known or needed; depth and visits are
      // larger, since each node is walked once per mask.
      const bool wide = memo != nullptr;
      if (wide && mask == 0) return unknown;
      if (depth > (wide ? kWideIndexDepth : 64u) || ++visits > (wide ? kWideIndexVisits : kWindowIndexVisits)) return unknown;
      const auto unite = [&](const WindowIndexBits& a, const WindowIndexBits& b) {
        return WindowIndexBits{std::min(a.lo, b.lo), std::max(a.hi, b.hi), std::min(a.zeros, b.zeros)};
      };
      const auto integer_source = [&](const v::ValueType& source_type) {
        return source_type.isScalar() && (source_type.element().isInteger() || source_type.element().kind() == v::ElementKind::Bit);
      };
      // An integer-to-integer conversion keeps the low bits; a wider unsigned destination of an
      // unsigned or bit source has zero high bits.
      const auto convert = [&](const v::Value& source) -> WindowIndexBits {
        const auto& source_type = graph_.type(source);
        if (!integer_source(source_type)) return unknown;
        const auto source_width = static_cast<unsigned>(source_type.bitSize());
        if (source_width == 0 || source_width > 64) return unknown;
        const std::uint64_t source_full = source_width == 64 ? UINT64_MAX : (std::uint64_t{1} << source_width) - 1;
        if ((mask & ~source_full) && source_type.element().kind() == v::ElementKind::SignedInteger) return unknown;
        auto inner = WindowIndexRange(source, mask & source_full, depth + 1, visits, memo);
        inner.zeros = std::min(inner.zeros, width);
        return inner;
      };
      if (value.conversion()) {
        const auto& spec = *value.conversion()->spec;
        if (spec.attributes != v::ConversionAttributes{}) return unknown;
        return convert(value.conversion()->source);
      }
      if (value.threadSelector() || !value.indices().empty()) {
        if (!value.indices().empty()) return unknown;
        return WindowIndexRange(value.withoutSelection(), mask, depth + 1, visits, memo);
      }
      const auto& node = graph_.definingNode(value);
      // Wider walk only: a ld.local of a scalar slot (LocalSlotZeros) whose .local memory only aligned scalar
      // st.local of its width write (LocalStoreWidth) reads the bytes of one store of this path before it
      // (local memory has no initial contents: elimination refuses an unwritten read), so its value is one
      // of those stores' values: the union of their ranges.
      if (wide && dynamic_cast<const v::LoadOp*>(&node.operation())) {
        const auto found = local_load_values_.find(value.nodeId());
        if (local_values_open_ || found == local_load_values_.end() || !found->second) return unknown;
        std::optional<WindowIndexBits> stored;
        for (std::size_t n = 0; n < found->second; ++n) {
          if (graph_.type(local_stored_values_[n]).bitSize() != width) return unknown;
          const auto bits = WindowIndexRange(local_stored_values_[n], mask, depth + 1, visits, memo);
          stored = stored ? unite(*stored, bits) : bits;
        }
        return *stored;
      }
      // Wider walk only: a thread forward (shfl or vote sources across producer templates) stores one
      // operand per instance, that source thread's own value; a reader selects one instance, so its
      // value lies in the union over every instance's operand. O(instances) memoized visits.
      if (wide && dynamic_cast<const v::ThreadForwardOp*>(&node.operation())) {
        std::optional<WindowIndexBits> forwarded;
        for (std::size_t k = 0; k < node.instanceCount(); ++k) {
          const auto instance = node.instanceOperands(k);
          for (const auto& operand : instance.span()) {
            const auto bits = WindowIndexRange(operand, mask, depth + 1, visits, memo);
            forwarded = forwarded ? unite(*forwarded, bits) : bits;
          }
        }
        return forwarded ? *forwarded : unknown;
      }
      // A node whose instances store their own operands may differ per thread: not walked.
      if (node.storedInstanceCount() != 1 && node.instanceCount() != 1) return unknown;
      const auto& operation = node.operation();
      const auto literal_bits = [&](const std::string& text) -> std::optional<std::uint64_t> {
        if (text.empty() || !(std::isdigit(static_cast<unsigned char>(text[0])) || text[0] == '-')) return std::nullopt;
        const auto parsed = ParseInteger(text);
        if (!parsed || *parsed < -(Integer(1) << 63) || *parsed > Integer(UINT64_MAX)) return std::nullopt;
        const Integer modulus = width == 64 ? (Integer(1) << 64) : (Integer(1) << width);
        Integer bits = *parsed % modulus;
        if (bits < 0) bits += modulus;
        return bits.convert_to<std::uint64_t>();
      };
      const auto constant_bits = [&](std::uint64_t c) {
        const auto masked = c & mask;
        return WindowIndexBits{masked, masked, c ? static_cast<unsigned>(std::countr_zero(c)) : width};
      };
      if (const auto* constant = dynamic_cast<const v::ConstantOp*>(&operation)) {
        if (constant->pointer()) return unknown;
        const auto c = literal_bits(constant->literal());
        return c ? constant_bits(*c) : unknown;
      }
      if (const auto* parameter = dynamic_cast<const v::InputParameterOp*>(&operation)) {
        const auto c = parameter->specializedLiteral() ? literal_bits(*parameter->specializedLiteral()) : std::nullopt;
        return c ? constant_bits(*c) : unknown;
      }
      if (const auto* coordinate = dynamic_cast<const v::CoordinateOp*>(&operation)) {
        if (coordinate->kind() != v::CoordinateKind::ThreadIndex) return unknown;
        const auto extent = facts_.launch().block_dim()[static_cast<unsigned>(coordinate->axis())];
        if (!extent || std::uint64_t{extent} - 1 > mask) return unknown;
        return {0, std::uint64_t{extent} - 1, 0};
      }
      const auto operands = graph_.instance(value).operands;
      if (dynamic_cast<const v::BitcastOp*>(&operation) && operands.size() == 1) return convert(operands[0]);
      if (const auto* conversion = dynamic_cast<const v::ConvertOp*>(&operation)) {
        if (conversion->attributes() != v::ConversionAttributes{} || operands.size() != 1) return unknown;
        return convert(operands[0]);
      }
      if (dynamic_cast<const v::SelectOp*>(&operation) && operands.size() == 3)
        return unite(WindowIndexRange(operands[1], mask, depth + 1, visits, memo), WindowIndexRange(operands[2], mask, depth + 1, visits, memo));
      if (dynamic_cast<const v::ThreadForwardOp*>(&operation) && !operands.empty()) {
        auto result = WindowIndexRange(operands[0], mask, depth + 1, visits, memo);
        for (std::size_t n = 1; n < operands.size(); ++n) result = unite(result, WindowIndexRange(operands[n], mask, depth + 1, visits, memo));
        return result;
      }
      // a + b, a * b, a * b + c over the whole width, when no bound wraps.
      const auto arithmetic = [&](v::Value a, v::Value b, std::optional<v::Value> addend, bool multiply) -> WindowIndexBits {
        const auto x = WindowIndexRange(a, full, depth + 1, visits, memo), y = WindowIndexRange(b, full, depth + 1, visits, memo);
        const auto z = addend ? WindowIndexRange(*addend, full, depth + 1, visits, memo) : WindowIndexBits{0, 0, width};
        const unsigned __int128 lo = multiply ? (unsigned __int128)x.lo * y.lo + z.lo : (unsigned __int128)x.lo + y.lo;
        const unsigned __int128 hi = multiply ? (unsigned __int128)x.hi * y.hi + z.hi : (unsigned __int128)x.hi + y.hi;
        const unsigned zeros = multiply ? std::min(std::min(x.zeros + y.zeros, width), z.zeros) : std::min(x.zeros, y.zeros);
        if (hi > full) return {0, mask, zeros};
        // Under a narrower mask only the bound survives: (a + b) & mask <= min(a + b, mask).
        if (mask != full) return {0, std::min(static_cast<std::uint64_t>(hi), mask), zeros};
        return {static_cast<std::uint64_t>(lo), static_cast<std::uint64_t>(hi), zeros};
      };
      if (const auto* scalar = dynamic_cast<const v::PtxScalarOp*>(&operation)) {
        if (scalar->opcode() == v::PtxScalarOpcode::MultiplyAdd && operands.size() == 3 &&
            !scalar->attributes().carry_in && !scalar->attributes().carry_out &&
            std::find(scalar->attributes().modifiers.begin(), scalar->attributes().modifiers.end(), "lo") !=
                scalar->attributes().modifiers.end())
          return arithmetic(operands[0], operands[1], operands[2], true);
        return unknown;
      }
      // Wider walk only: under a mask of low bits m, ~a & m = m - (a & m).
      const bool low_mask = (mask & (mask + 1)) == 0;
      if (const auto* unary = dynamic_cast<const v::UnaryOp*>(&operation);
          wide && unary && unary->opcode() == v::UnaryOpcode::BitNot && operands.size() == 1) {
        if (!low_mask) return unknown;
        const auto x = WindowIndexRange(operands[0], mask, depth + 1, visits, memo);
        return {mask - x.hi, mask - x.lo, 0};
      }
      const auto* binary = dynamic_cast<const v::BinaryOp*>(&operation);
      if (!binary || binary->attributes().saturate || operands.size() != 2) return unknown;
      const auto shift_amount = [&](const v::Value& amount) -> std::optional<unsigned> {
        const auto bits = WindowIndexRange(amount, UINT64_MAX, depth + 1, visits, memo);
        if (bits.lo != bits.hi || bits.lo >= width) return std::nullopt;
        return static_cast<unsigned>(bits.lo);
      };
      switch (binary->opcode()) {
        case v::BinaryOpcode::Maximum:
        case v::BinaryOpcode::Minimum:
          return unite(WindowIndexRange(operands[0], mask, depth + 1, visits, memo), WindowIndexRange(operands[1], mask, depth + 1, visits, memo));
        case v::BinaryOpcode::BitAnd: {
          const auto x = WindowIndexRange(operands[0], full, depth + 1, visits, memo), y = WindowIndexRange(operands[1], full, depth + 1, visits, memo);
          // a & b <= min(a, b); with a constant side the other is read under the narrower mask.
          if (y.lo == y.hi) {
            auto inner = WindowIndexRange(operands[0], mask & y.lo, depth + 1, visits, memo);
            inner.hi = std::min(inner.hi, mask & y.lo);
            inner.zeros = std::max(inner.zeros, y.zeros);
            return inner;
          }
          if (x.lo == x.hi) {
            auto inner = WindowIndexRange(operands[1], mask & x.lo, depth + 1, visits, memo);
            inner.hi = std::min(inner.hi, mask & x.lo);
            inner.zeros = std::max(inner.zeros, x.zeros);
            return inner;
          }
          return {0, std::min({mask, x.hi, y.hi}), std::max(x.zeros, y.zeros)};
        }
        case v::BinaryOpcode::BitOr: {
          const auto x = WindowIndexRange(operands[0], mask, depth + 1, visits, memo), y = WindowIndexRange(operands[1], mask, depth + 1, visits, memo);
          if (x.hi == 0) return y;
          if (y.hi == 0) return x;
          const unsigned __int128 hi = (unsigned __int128)x.hi + y.hi;
          return {std::max(x.lo, y.lo), hi > mask ? mask : static_cast<std::uint64_t>(hi), std::min(x.zeros, y.zeros)};
        }
        case v::BinaryOpcode::ShiftLeft: {
          const auto amount = shift_amount(operands[1]);
          if (!amount) return unknown;
          auto inner = WindowIndexRange(operands[0], mask >> *amount, depth + 1, visits, memo);
          return {inner.lo << *amount, inner.hi << *amount, std::min(inner.zeros + *amount, width)};
        }
        case v::BinaryOpcode::ShiftRight: {
          if (value_type.element().kind() == v::ElementKind::SignedInteger) return unknown;
          const auto amount = shift_amount(operands[1]);
          if (!amount) return unknown;
          auto inner = WindowIndexRange(operands[0], (mask << *amount) & full, depth + 1, visits, memo);
          return {inner.lo >> *amount, inner.hi >> *amount, inner.zeros > *amount ? inner.zeros - *amount : 0};
        }
        case v::BinaryOpcode::BitXor: {
          // Wider walk only: under a mask of low bits m, a ^ c is m - (a & m) when c & m = m, and a when
          // c & m = 0.
          if (!wide || !low_mask) return unknown;
          const auto x = WindowIndexRange(operands[0], mask, depth + 1, visits, memo);
          const auto y = WindowIndexRange(operands[1], mask, depth + 1, visits, memo);
          for (const auto& [constant, other] : {std::pair{y, x}, std::pair{x, y}}) {
            if (constant.lo != constant.hi) continue;
            if (constant.lo == mask) return {mask - other.hi, mask - other.lo, 0};
            if (constant.lo == 0) return other;
          }
          return unknown;
        }
        case v::BinaryOpcode::Add:
          return arithmetic(operands[0], operands[1], std::nullopt, false);
        case v::BinaryOpcode::Multiply: {
          if (binary->attributes().multiply_mode == v::IntegerMultiplyMode::Low)
            return arithmetic(operands[0], operands[1], std::nullopt, true);
          // Wider walk only: mul.wide of two unsigned (or bit) n-bit operands is their exact 2n-bit
          // product, which cannot wrap.
          if (!wide || binary->attributes().multiply_mode != v::IntegerMultiplyMode::Wide) return unknown;
          const auto& a = graph_.type(operands[0]);
          const auto& b = graph_.type(operands[1]);
          const auto narrow = [&](const v::ValueType& t) {
            return t.isScalar() && 2 * t.bitSize() == width && t.element().kind() != v::ElementKind::SignedInteger &&
                   (t.element().isInteger() || t.element().kind() == v::ElementKind::Bit);
          };
          if (!narrow(a) || !narrow(b)) return unknown;
          const auto half = (std::uint64_t{1} << (width / 2)) - 1;
          const auto x = WindowIndexRange(operands[0], half, depth + 1, visits, memo);
          const auto y = WindowIndexRange(operands[1], half, depth + 1, visits, memo);
          const auto lo = x.lo * y.lo, hi = x.hi * y.hi;  // < 2^width: no wrap
          const unsigned zeros = std::min(x.zeros + y.zeros, width);
          if (mask != full) return {0, std::min(hi, mask), zeros};
          return {lo, hi, zeros};
        }
        default:
          return unknown;
      }
  }();
  if (keyed) memo->emplace(key, bits);
  return bits;
}

// The low zero bits of a .local address's offset from its one .local symbol: the address's integer adds
// (through bit reinterpretations) have exactly one leaf that is a .local symbol constant, and the others'
// low zero bits (WindowIndexRange, wider walk; a sum's low bits are those of its terms modulo 2^n, so
// wrapping and integer conversions keep them). None for any other form. At most 256 add nodes.
std::optional<unsigned> ValueTemplateExtractor::LocalSlotZeros(v::Value address) {
  std::vector<v::Value> pending{address};
  unsigned symbols = 0, zeros = 64, visits = 0, steps = 0;
  WindowIndexMemo memo;
  while (!pending.empty()) {
    if (++steps > 256) return std::nullopt;
    auto value = pending.back();
    pending.pop_back();
    if (!value.indices().empty() || value.threadSelector()) return std::nullopt;
    if (value.conversion()) {
      if (value.conversion()->spec->kind != v::TypeConversionKind::Bitcast) return std::nullopt;
      pending.push_back(value.conversion()->source);
      continue;
    }
    const auto& operation = graph_.definingNode(value).operation();
    if (const auto* constant = dynamic_cast<const v::ConstantOp*>(&operation); constant && constant->pointer()) {
      if (constant->pointer()->addressing != "local") return std::nullopt;
      ++symbols;
      continue;
    }
    const auto operands = graph_.instance(value).operands;
    if (dynamic_cast<const v::BitcastOp*>(&operation) && operands.size() == 1) { pending.push_back(operands[0]); continue; }
    if (const auto* add = dynamic_cast<const v::BinaryOp*>(&operation);
        add && add->opcode() == v::BinaryOpcode::Add && !add->attributes().saturate && operands.size() == 2) {
      pending.push_back(operands[0]);
      pending.push_back(operands[1]);
      continue;
    }
    const auto& type = graph_.type(value);
    if (!type.isScalar() || !type.bitSize() || type.bitSize() > 64) return std::nullopt;
    const auto full = type.bitSize() == 64 ? UINT64_MAX : (std::uint64_t{1} << type.bitSize()) - 1;
    zeros = std::min(zeros, WindowIndexRange(value, full, 0, visits, &memo).zeros);
  }
  if (symbols != 1) return std::nullopt;
  return zeros;
}

// The one byte width of every instruction of the function that may write .local memory (the executor's
// rule, slot_resolver.cpp MayWriteLocalMemory: a call, a local or generic write, an unsupported memory
// effect without a space) when each is a scalar st.local whose only other modifier is its type; none
// otherwise. Computed once per extractor: O(instructions).
std::optional<unsigned> ValueTemplateExtractor::LocalStoreWidth() {
  if (local_store_width_) return *local_store_width_;
  std::optional<unsigned> width;
  bool plain = true;
  for (const auto& w : function_.instructions) {
    const auto& s = w.semantics;
    const bool may = w.control == "call" ||
        (!s.memory_space ? s.operation == "unsupported" && (s.memory_effect || s.asynchronous)
                         : (*s.memory_space == "local" || *s.memory_space == "generic") && s.memory_mode &&
                               *s.memory_mode != "read");
    if (!may) continue;
    std::optional<Type> type;
    bool scalar = w.opcode == "st" && s.memory_space == std::optional<std::string>("local") && w.operands.size() == 2;
    for (const auto& modifier : w.modifiers) {
      if (auto parsed = PtxType(modifier)) type = *parsed;
      else if (modifier != "local") scalar = false;
    }
    if (scalar) scalar = !Trim(module_.view(w.operands[1])).starts_with('{');
    if (!scalar || !type || type->elements != 1 || type->bits % 8 || (width && *width != type->bits / 8)) {
      plain = false;
      break;
    }
    width = type->bits / 8;
  }
  local_store_width_ = plain ? width : std::optional<unsigned>{};
  return *local_store_width_;
}


void ValueTemplateExtractor::Memory() {
  const auto &i = *instruction_;
  // st.bulk [a], size, 0: one whole-byte zero literal of `size` bytes at a, the representation of
  // a cp.async or TMA zero fill, so that a consumer may read any element range of it.
  if (i.opcode == "st" && Has(i, "bulk")) {
    const auto size = i.operands.size() == 3 ? Known(Trim(module_.view(i.operands[1]))) : std::nullopt;
    const auto init = i.operands.size() == 3 ? Known(Trim(module_.view(i.operands[2]))) : std::nullopt;
    if (!size || !init || *init != 0 || *size <= 0 || *size > (Integer(1) << 20) || *size % 8) {
      Fail("unsupported_bulk_store", "st.bulk needs a known size (a positive multiple of 8) and initval 0");
      Invalidate(); return;
    }
    if (!Has(i, "shared::cta")) {
      Fail("unsupported_bulk_store", "st.bulk with generic addressing is not placed"); Invalidate(); return;
    }
    const auto destination = SpaceAddress(module_.view(i.operands[0]), "shared", std::nullopt);
    if (!destination) { Invalidate(); return; }
    const auto zero = Add(std::make_unique<v::ConstantOp>(
        v::ValueType::matrix(v::ElementType::bit(8), {size->convert_to<std::uint32_t>()}), "0"), {}, origin_).result();
    Add(std::make_unique<v::StoreOp>(), {*destination, zero}, origin_);
    return;
  }
  // The optional cache policy is a performance hint, not a data operand. An st.async's third
  // operand is its completion mbarrier, not data.
  const bool cache_hint = Has(i, "L2::cache_hint");
  const bool async_store = i.opcode == "st" && i.semantics.operation == "st_async_complete_tx";
  if (async_store) {
    for (const auto &modifier : i.modifiers)
      if (!PtxType(modifier) && !In(modifier, {"async", "weak", "shared::cluster", "mbarrier::complete_tx::bytes", "v2", "v4"})) {
        Fail("unsupported_memory_operands", "Unsupported st.async modifier"); Invalidate(); return;
      }
  }
  if (i.operands.size() != (cache_hint || async_store ? 3u : 2u) || (cache_hint && async_store)) {
    Fail("unsupported_memory_operands", "Memory operand form is not a scalar address plus value/register vector"); Invalidate(); return;
  }
  std::optional<Type> type;
  std::uint32_t count = 1;
  for (const auto &modifier : i.modifiers) {
    if (auto parsed = PtxType(modifier)) type = *parsed;
    if (modifier == "v2") count = 2;
    if (modifier == "v4") count = 4;
    if (modifier == "v8") count = 8;
  }
  if (!type || type->elements != 1) {
    Fail("unsupported_memory_type", "Memory element type is unsupported"); Invalidate(); return;
  }
  const bool load = i.opcode != "st";
  std::optional<std::pair<std::string, Integer>> parameter;
  if (load && Has(i, "param")) {
    const auto text = Trim(module_.view(i.operands[1]));
    if (text.size() >= 2 && text.front() == '[' && text.back() == ']')
      parameter = SplitAddress(std::string_view(text).substr(1, text.size() - 2));
    if (!parameter) {
      Fail("unresolved_parameter_field", "Parameter field requires a static base and constant byte offset"); Invalidate(); return;
    }
    if (const auto* known = facts_.Value(*record_, parameter->first)) {
      if (const auto* pointer = std::get_if<ParameterPointer>(known)) {
        parameter->first = pointer->region;
        parameter->second += pointer->offset;
      }
    } else if (auto symbol = ParameterSymbolRegister(parameter->first)) {
      parameter->first = std::move(*symbol);
    }
    const auto declaration = std::find_if(function_.parameters.begin(), function_.parameters.end(),
        [&](const auto& declared) { return declared.name == parameter->first; });
    if (declaration == function_.parameters.end()) {
      Fail("unresolved_parameter_field", "Parameter field address has no statically resolved kernel-parameter identity"); Invalidate(); return;
    }
    std::optional<Integer> extent;
    for (const auto& spelling : declaration->types) {
      const auto element = PtxType(spelling.starts_with('.') ? std::string_view(spelling).substr(1) : spelling);
      if (element && element->bits % 8 == 0) extent = element->bits / 8 * element->elements;
    }
    if (extent && declaration->array) {
      const auto& array = *declaration->array;
      const auto elements = array.size() >= 2 && array.front() == '[' && array.back() == ']'
          ? ParseInteger(std::string_view(array).substr(1, array.size() - 2)) : std::optional<Integer>{};
      if (elements && *elements >= 0) *extent *= *elements;
      else extent.reset();
    }
    const Integer bytes = Integer(count) * type->bits / 8;
    if (!extent || parameter->second < 0 || parameter->second + bytes > *extent) {
      Fail("parameter_field_out_of_bounds", "Parameter field access exceeds its declared PTX parameter storage"); Invalidate(); return;
    }
  }
  auto address = Address(std::string(module_.view(i.operands[load ? 1 : 0])));
  if (!address) { Invalidate(); return; }
  // Rule (shared window read): `ld.shared{::cta}.T d, [r + c]` whose register r the executor
  // cannot evaluate and whose value is `object + X` (one integer add of a statically declared
  // `.shared` object's symbol and an index X), for an object of S bytes at window address B
  // (FrontendConfig shared layout: the object's launch parameter). The read is the w-byte cell
  // at window offset B + X + c. When the bit pattern of X provably lies in [lo, hi] with its low z
  // bits zero (WindowIndexRange), w divides 2^z and c, and [lo + c, hi + c] lies in
  // [0, S - w], every value X takes is k w - c for a cell k in K = [(lo + c) / w, (hi + c) / w]:
  // the read becomes one Load W of the whole object (T[S / w], the native modifier
  // kSharedWindowRead, address operand the literal B) and d = select(X == k0 w - c, W[k0],
  // select(..., W[k_last])), the equalities in X's width. Exact: X equals one arm's constant, and
  // that arm's cell is the one the read addresses; the last arm is the only value left. W is read
  // at the read's own place in the checked order (memory_elimination.cpp, the window region), and
  // the synchronization stage checked the real access, whose unknown offset may meet any cell of
  // the window, against every write of the window. An index not proved inside the object keeps
  // the unresolved read (refused in the value stage): never assumed in range. Not in
  // demand mode (address DAGs keep their Load), not for vectors, extern (dynamic) objects or more
  // than kWindowCells arms. Cost: the index walk (at most 4096 nodes, no memo), one Load
  // and |K| compares, components and selects per read template (no instance or thread enumeration).
  // Value sets of computed indexes: only when that base attempt fails, a second attempt uses the
  // wider walk (WindowIndexRange with a memo: not / xor with a constant, a ld.local slot as the
  // union of the stores that may have written it) and accepts the address `(object + Z) + Y` with
  // X = Z + Y. Its window is built under the same checks (every value of X inside the object, at
  // most kWindowCells arms); otherwise the read stays unresolved. Cost of the second
  // attempt: one memoized walk (each node once per mask, at most 65,536 visits) per read template.
  if (load && count == 1 && !demand_mode && i.opcode == "ld" &&
      In(i.semantics.memory_space.value_or(""), {"shared", "shared.cta"})) {
    static constexpr std::uint64_t kWindowCells = 1024;  // arms; keeps an address DAG over the read inside its 4096-node budget
    std::optional<bool> shared_resolved;  // resources->Shared, asked once for both attempts
    const auto window = [&](bool wide) -> std::optional<Expression> {
      for (const auto &modifier : i.modifiers)
        if (!PtxType(modifier) && !In(modifier, {"shared", "shared::cta"})) return std::nullopt;
      if (type->bits % 8 || !type->value.isScalar()) return std::nullopt;
      const auto width = std::uint64_t{type->bits / 8};
      auto operand = Trim(module_.view(i.operands[1]));
      if (operand.size() < 2 || operand.front() != '[' || operand.back() != ']') return std::nullopt;
      const auto split = SplitAddress(std::string_view(operand).substr(1, operand.size() - 2));
      if (!split || !split->first.starts_with('%')) return std::nullopt;
      if (const auto* known = facts_.Value(*record_, split->first);
          known && !std::holds_alternative<std::monostate>(*known) &&
          !std::holds_alternative<LowBitsInteger>(*known)) return std::nullopt;  // known low bits: still unknown
      // The value view's slot resolution places a shared address it can evaluate at a constant
      // offset (SlotResolver::MemoryBody's first branch); such a read keeps its ordinary Load.
      if (resources) {
        if (!shared_resolved) {
          resources->SetLane(lane_);
          shared_resolved = resources->Shared(*record_, operand).has_value();
        }
        if (*shared_resolved) return std::nullopt;
      }
      const auto strip = [&](v::Value value) {
        for (unsigned depth = 0; depth < 8; ++depth) {
          if (value.conversion() && value.conversion()->spec->kind == v::TypeConversionKind::Bitcast)
            value = value.conversion()->source;
          else if (value.isBare() &&
                   dynamic_cast<const v::BitcastOp*>(&graph_.definingNode(value).operation()))
            value = graph_.instance(value).operands.at(0);
          else break;
        }
        return value;
      };
      const auto reg = Operand(split->first, U64());
      if (!reg || !reg->components.empty() || reg->missing_definition || reg->unassigned) return std::nullopt;
      const auto sum = strip(reg->value);
      if (!sum.isBare()) return std::nullopt;
      const auto* add = dynamic_cast<const v::BinaryOp*>(&graph_.definingNode(sum).operation());
      if (!add || add->opcode() != v::BinaryOpcode::Add || add->attributes().saturate) return std::nullopt;
      const auto sum_operands = graph_.instance(sum).operands;
      if (sum_operands.size() != 2) return std::nullopt;
      std::optional<std::string> symbol;
      v::Value index;
      for (unsigned side = 0; side < 2 && !symbol; ++side) {
        const auto base = strip(sum_operands[side]);
        if (!base.isBare()) continue;
        const auto* constant = dynamic_cast<const v::ConstantOp*>(&graph_.definingNode(base).operation());
        if (constant && constant->pointer() && constant->pointer()->addressing == "shared") {
          symbol = constant->literal();
          index = sum_operands[1 - side];
        }
      }
      // Wider attempt only: the address is `(object + Z) + Y` (either operand order of either add):
      // X = Z + Y, one integer add of the outer add's type (wrapping like the address), built only
      // when the window applies. Exact: (B + Z) + Y = B + (Z + Y) modulo 2^n.
      std::optional<std::pair<v::Value, v::Value>> terms;
      for (unsigned side = 0; wide && side < 2 && !symbol; ++side) {
        const auto inner = strip(sum_operands[side]);
        if (!inner.isBare()) continue;
        const auto* inner_add = dynamic_cast<const v::BinaryOp*>(&graph_.definingNode(inner).operation());
        if (!inner_add || inner_add->opcode() != v::BinaryOpcode::Add || inner_add->attributes().saturate) continue;
        const auto inner_operands = graph_.instance(inner).operands;
        if (inner_operands.size() != 2) continue;
        for (unsigned k = 0; k < 2 && !symbol; ++k) {
          const auto base = strip(inner_operands[k]);
          if (!base.isBare()) continue;
          const auto* constant = dynamic_cast<const v::ConstantOp*>(&graph_.definingNode(base).operation());
          if (!constant || !constant->pointer() || constant->pointer()->addressing != "shared") continue;
          const auto z = inner_operands[1 - k], y = sum_operands[1 - side];
          if (z.pointer() || y.pointer() || graph_.type(z) != graph_.type(sum) || graph_.type(y) != graph_.type(sum)) continue;
          symbol = constant->literal();
          terms = std::pair{z, y};
        }
      }
      if (!symbol) return std::nullopt;
      const auto& index_type = terms ? graph_.type(sum) : graph_.type(index);
      if (!index_type.isScalar() || !index_type.element().isInteger() || (!terms && index.pointer())) return std::nullopt;
      const auto index_bits = index_type.bitSize();
      if (index_bits != 32 && index_bits != 64) return std::nullopt;
      // The object's declared byte size: `.shared [.align A] .T name[N]` (static objects only).
      std::optional<std::uint64_t> object_bytes;
      const auto declared = [&](const auto& directives) {
        for (const auto& directive : directives) {
          const std::string text(module_.view(directive.source));
          if (text.find(".shared") == std::string::npos || text.find(".extern") != std::string::npos) continue;
          const auto at = text.find(*symbol);
          if (at == std::string::npos || at == 0 || !std::isspace(static_cast<unsigned char>(text[at - 1]))) continue;
          auto rest = std::string_view(text).substr(at + symbol->size());
          while (!rest.empty() && std::isspace(static_cast<unsigned char>(rest.front()))) rest.remove_prefix(1);
          if (rest.empty() || rest.front() != '[') continue;
          const auto close = rest.find(']');
          if (close == std::string_view::npos) continue;
          const auto elements = ParseInteger(Trim(rest.substr(1, close - 1)));
          // The element type: the last `.T` token before the name.
          const auto head = std::string_view(text).substr(0, at);
          const auto dot = head.rfind('.');
          if (!elements || *elements <= 0 || dot == std::string_view::npos) continue;
          auto token = head.substr(dot + 1);
          while (!token.empty() && std::isspace(static_cast<unsigned char>(token.back()))) token.remove_suffix(1);
          const auto element = PtxType(token);
          if (!element || element->bits % 8) continue;
          const Integer bytes = *elements * (element->bits / 8) * element->elements;
          if (bytes > Integer(1) << 32) continue;
          if (object_bytes) return false;  // declared twice: not decided here
          object_bytes = bytes.convert_to<std::uint64_t>();
        }
        return true;
      };
      if (!declared(module_.directives) || !declared(function_.directives) || !object_bytes) return std::nullopt;
      const auto base = facts_.launch().parameters().find(*symbol);
      if (base == facts_.launch().parameters().end() || base->second < 0 ||
          base->second + *object_bytes > Integer(1) << 32) return std::nullopt;
      const auto cells = *object_bytes / width;
      if (!cells) return std::nullopt;
      const std::uint64_t mask = index_bits == 64 ? UINT64_MAX : (std::uint64_t{1} << index_bits) - 1;
      unsigned visits = 0;
      WindowIndexMemo memo;
      WindowIndexMemo* const wider = wide ? &memo : nullptr;
      auto bits = terms ? WindowIndexBits{} : WindowIndexRange(index, mask, 0, visits, wider);
      if (terms) {
        // X = Z + Y in the index width, bounded when the sum of the bounds does not wrap.
        const auto z = WindowIndexRange(terms->first, mask, 0, visits, wider);
        const auto y = WindowIndexRange(terms->second, mask, 0, visits, wider);
        if (Integer(z.hi) + Integer(y.hi) > Integer(mask)) return std::nullopt;
        bits = {z.lo + y.lo, z.hi + y.hi, std::min(z.zeros, y.zeros)};
      }
      // Every value of X is k w - c for a cell k of K (see the rule above).
      const Integer displacement = split->second;
      if (bits.zeros < 64 && (std::uint64_t{1} << bits.zeros) % width) return std::nullopt;
      if (displacement % Integer(width) != 0) return std::nullopt;
      const Integer first = Integer(bits.lo) + displacement, last = Integer(bits.hi) + displacement;
      if (first < 0 || last + Integer(width) > Integer(*object_bytes)) return std::nullopt;
      const auto first_cell = (first / Integer(width)).convert_to<std::uint64_t>();
      const auto last_cell = (last / Integer(width)).convert_to<std::uint64_t>();
      if (last_cell - first_cell + 1 > kWindowCells) return std::nullopt;
      if (terms)
        index = Add(std::make_unique<v::BinaryOp>(v::BinaryOpcode::Add, index_type), {terms->first, terms->second},
                    origin_).result();
      v::PointerProperties pointer{"", "shared", {}, {}};
      pointer.owner_cta = cta_;
      const auto origin_value = graph_.asPointer(
          Add(std::make_unique<v::ConstantOp>(U32().value, base->second.convert_to<std::string>()), {}, origin_).result(),
          pointer);
      v::MemoryAttributes window_attributes;
      window_attributes.native_modifiers = {std::string(sentryward::value_analysis::kSharedWindowRead)};
      const auto whole = Add(std::make_unique<v::LoadOp>(
          v::ValueType::matrix(type->value.element(), {cells}), window_attributes), {origin_value}, origin_).result();
      const auto element = [&](std::uint64_t cell) {
        return graph_.component(whole, {Constant(U32(), std::to_string(cell)).value});
      };
      const bool signed_index = index_type.element().kind() == v::ElementKind::SignedInteger;
      const auto place_literal = [&](std::uint64_t cell) {
        // X = k w - c, which lies in [lo, hi] (no wrap: first >= 0 above).
        const auto place = (Integer(cell * width) - displacement).convert_to<std::uint64_t>();
        const auto literal = signed_index && index_bits == 32 ? std::to_string(static_cast<std::int32_t>(place))
            : signed_index ? std::to_string(static_cast<std::int64_t>(place)) : std::to_string(place);
        return Add(std::make_unique<v::ConstantOp>(index_type, literal), {}, origin_).result();
      };
      // Cells [from, to] as select(X == place(from), W[from], ...), the last arm the only value left.
      const auto chain = [&](std::uint64_t from, std::uint64_t to) {
        v::Value result = element(to);
        for (std::uint64_t cell = to; cell-- > from;) {
          const auto hit = Add(std::make_unique<v::CompareOp>(v::ComparePredicate::Equal, Pred().value),
                               {index, place_literal(cell)}, origin_).result();
          result = Add(std::make_unique<v::SelectOp>(type->value), {hit, element(cell), result}, origin_).result();
        }
        return result;
      };
      // Wider attempt only, for more than kWindowLeaf arms: a balanced tree select(X < place(m), cells
      // [from, m), cells [m, to]) over chains of at most kWindowLeaf arms, so nested selections stay
      // about log2(|K| / kWindowLeaf) + kWindowLeaf deep (the importer bounds their depth). Exact: X is
      // one of the places, which increase with the cell, so X < place(m) exactly when its cell is
      // before m. Only where every place is below the signed range's top (Less on a signed index).
      static constexpr std::uint64_t kWindowLeaf = 16;
      const bool ordered = !signed_index || Integer(bits.hi) < (Integer(1) << (index_bits - 1));
      std::function<v::Value(std::uint64_t, std::uint64_t)> tree = [&](std::uint64_t from, std::uint64_t to) {
        if (to - from < kWindowLeaf) return chain(from, to);
        const auto middle = from + (to - from + 1) / 2;
        const auto below = Add(std::make_unique<v::CompareOp>(v::ComparePredicate::Less, Pred().value),
                               {index, place_literal(middle)}, origin_).result();
        const auto left = tree(from, middle - 1);
        const auto right = tree(middle, to);
        return Add(std::make_unique<v::SelectOp>(type->value), {below, left, right}, origin_).result();
      };
      const auto result = wide && ordered && last_cell - first_cell >= kWindowLeaf ? tree(first_cell, last_cell)
                                                                                   : chain(first_cell, last_cell);
      return Expression{result, *type};
    };
    // The base attempt first; the wider one (value sets of computed indexes) only when it fails.
    auto built = window(false);
    if (!built) built = window(true);
    if (built) { Bind(std::string(Trim(module_.view(i.operands[0]))), *built); return; }
  }
  auto text = Trim(module_.view(i.operands[load ? 0 : 1]));
  if (text.starts_with('{') && text.ends_with('}')) text = text.substr(1, text.size() - 2);
  const auto components = Split(text, ',');
  if (components.size() != count) {
    Fail("unsupported_memory_vector", "Memory vector width disagrees with explicit register components"); Invalidate(); return;
  }
  // Scalar memory components share the native instruction/occurrence origin.
  // The component label records their precise byte/register association; this
  // is not a source-language tensor or a cross-thread assembled value.
  for (std::uint32_t n = 0; n < count; ++n) {
    auto component_address = *address;
    if (n) {
      auto offset = Constant(address->type, std::to_string(n * type->bits / 8));
      component_address = {Operation("ptx.address_add", "vector component byte offset", {address->type}, {*address, offset}).result(), address->type};
    }
    std::string mnemonic = i.opcode;
    for (const auto &modifier : i.modifiers) mnemonic += '.' + modifier;
    v::MemoryAttributes attributes;
    if (load && Has(i, "param")) {
      const Integer offset = parameter->second + n * type->bits / 8;
      std::optional<v::PointerProperties> pointer;
      for (const auto& binding : facts_.launch().pointer_parameters())
        if ((binding.parameter == parameter->first || (binding.parameter_index &&
              *binding.parameter_index < function_.parameters.size() &&
              function_.parameters[*binding.parameter_index].name == parameter->first)) &&
            offset == binding.byte_offset && type->bits / 8 == binding.width_bytes) {
          pointer = v::PointerProperties{binding.resource, "global", {}, {}};
          // A resource handle (input.argN.offset) is not necessarily the
          // allocation identity used by the checked memory model. Preserve
          // the declared object identity for an actual allocation-base input.
          // A nonzero suballocation base is not an allocation-base pointer.
          for(const auto& resource:facts_.launch().resources())
            if(resource.value("id",std::string{})==binding.resource && resource.contains("allocation")) {
              const auto& allocation=resource.at("allocation");
              if(allocation.value("resolution",std::string{})=="concrete" &&
                  allocation.value("base_byte_offset",nlohmann::json(0))==nlohmann::json(0)) {
                pointer->identity=allocation.at("object").get<std::string>();
                pointer->addressing=resource.value("space",std::string("global"));
              }
              break;
            }
        }
      std::optional<std::string> specialized;
      // A floating field is specialized by its exact bits, read as b<width>.
      const bool floating = !type->value.element().isBitLike() && type->value.isScalar() &&
          type->value.element().kind() == v::ElementKind::Floating;
      const auto read_type = floating ? *PtxType("b" + std::to_string(type->bits)) : *type;
      if (!pointer && (type->value.element().isBitLike() || floating) && type->bits <= 64) {
        // Carry the existing public-input specialization across the value
        // boundary. Do not use simulated memory values or register contracts.
        if (auto region = facts_.launch().parameter_regions().find(parameter->first);
            region != facts_.launch().parameter_regions().end() && offset <= INT64_MAX) {
          if (auto value = region->second.ReadInteger(offset.convert_to<std::int64_t>(), type->bits / 8,
                  type->value.element().kind() == v::ElementKind::SignedInteger))
            specialized = value->convert_to<std::string>();
        } else if (count == 1 && !floating) {
          auto spelling = Trim(module_.view(i.operands[1]));
          if (spelling.starts_with('[') && spelling.ends_with(']'))
            spelling = Trim(std::string_view(spelling).substr(1, spelling.size() - 2));
          if (auto value = facts_.launch().parameters().find(spelling); value != facts_.launch().parameters().end())
            specialized = value->second.convert_to<std::string>();
        }
      }
      if (floating && specialized) {
        const auto &node = Add(std::make_unique<v::InputParameterOp>(read_type.value,
            parameter->first + "+" + offset.convert_to<std::string>(), pointer, specialized), {}, origin_);
        auto value = Reinterpret(Expression{node.result(), read_type}, *type);
        if (!value) { Invalidate(); return; }
        Bind(components[n], *value);
        continue;
      }
      const auto &node = Add(std::make_unique<v::InputParameterOp>(type->value,
          parameter->first + "+" + offset.convert_to<std::string>(), pointer, specialized), {}, origin_);
      Bind(components[n], {node.result(), *type});
      continue;
    }
    // A .local slot of the one store width (LocalStoreWidth) at an address aligned to it on its symbol
    // (LocalSlotZeros): stores keep their values in order, a load the number stored before it, for the
    // wider index walk. A misaligned scalar st.local closes the record. O(address adds) per access.
    const bool local_slot = count == 1 && i.semantics.memory_space == std::optional<std::string>("local") &&
        !local_values_open_ && type->bits % 8 == 0 && LocalStoreWidth() == type->bits / 8;
    const auto aligned = [&] {
      const auto zeros = LocalSlotZeros(component_address.value);
      return zeros && (*zeros >= 63 || (std::uint64_t{1} << *zeros) % (type->bits / 8) == 0);
    };
    if (load) {
      std::vector<v::Value> operands{component_address.value};
      const auto &node = Add(std::make_unique<v::LoadOp>(type->value, attributes), std::move(operands), origin_);
      if (local_slot && !i.predicate && aligned()) {
        auto& stored = local_load_values_[node.result().nodeId()];
        stored = std::max(stored, local_stored_values_.size());
      }
      Bind(components[n], {node.result(), *type});
    } else {
      auto value = Operand(components[n], *type);
      if (value && type->value.isScalar() && type->value.element().isBitLike() &&
          value->type.value.bitSize() > type->value.bitSize()) {
        // Narrow stores use the low bits, including packed register values.
        value = Part(*value, *type, 0);
      }
      if (value) value = Reinterpret(*value, *type);
      if (!value) continue;
      std::vector<v::Value> operands{component_address.value, value->value};
      Add(std::make_unique<v::StoreOp>(attributes), std::move(operands), origin_);
      if (local_slot) {
        if (aligned()) local_stored_values_.push_back(value->value);
        else local_values_open_ = true;
      }
    }
  }
}

void ValueTemplateExtractor::BulkCopy() {
  const auto& i = *instruction_;
  std::vector<std::string> spaces;
  std::set<std::string> seen;
  // A load completes on an mbarrier; a store (shared::cta to global) through bulk async-groups.
  const bool store = i.semantics.operation == "bulk_copy";
  for (const auto& modifier : i.modifiers) {
    if (!In(modifier, {"async", "bulk", "weak", "shared::cta", "shared::cluster", "global",
                       store ? "bulk_group" : "mbarrier::complete_tx::bytes", "L2::cache_hint"}) ||
        !seen.insert(modifier).second) {
      Fail("unsupported_bulk_copy", "Unsupported linear bulk-copy modifier"); return;
    }
    if (In(modifier, {"shared::cta", "shared::cluster", "global"})) spaces.push_back(modifier);
  }
  if (spaces.size() != 2 ||
      !(store ? spaces[0] == "global" && spaces[1] == "shared::cta" && Has(i, "bulk_group")
              : (In(spaces[0], {"shared::cta", "shared::cluster"}) && spaces[1] == "global") ||
                (spaces[0] == "shared::cluster" && spaces[1] == "shared::cta")) ||
      (Has(i, "L2::cache_hint") && !store && spaces[1] != "global") ||
      i.operands.size() != (Has(i, "L2::cache_hint") ? 1u : 0u) + (store ? 3u : 4u)) {
    Fail("unsupported_bulk_copy", "Unsupported linear bulk-copy operands or spaces"); return;
  }
  const auto bytes = Known(Trim(module_.view(i.operands[2])));
  if (!bytes || *bytes <= 0 || *bytes > UINT32_MAX || *bytes % 16 != 0) {
    Fail("unsupported_bulk_copy", "Bulk-copy byte count must be a positive constant multiple of 16"); return;
  }
  const auto size = bytes->convert_to<std::uint64_t>();
  const bool cluster = spaces[0] == "shared::cluster" && spaces[1] == "shared::cta";
  const auto destination = LinearBulkEndpoint(0, size, spaces[0], cluster),
             source = LinearBulkEndpoint(1, size, spaces[1], cluster);
  if (!destination || !source) {
    Fail("unsupported_bulk_copy", "Bulk-copy endpoint requires a resolved allocation and byte range"); return;
  }
  const auto type = v::ValueType::matrix(v::ElementType::bit(8), {size});
  auto data = Add(std::make_unique<v::LoadOp>(type), {*source}, origin_).result();
  Add(std::make_unique<v::StoreOp>(), {*destination, data}, origin_);
}

// The address of a linear bulk operand (`[...]` of `size` bytes in `space`): the slot value
// of its resolved constant binding, else the operand as a pointer of that space. A shared::cluster
// to shared::cta copy has no pointer fallback.
std::optional<v::Value> ValueTemplateExtractor::LinearBulkEndpoint(unsigned operand, std::uint64_t size,
                                                                   const std::string& space, bool cluster_source) {
  const auto& i = *instruction_;
  auto text = Trim(module_.view(i.operands[operand]));
  if (!text.starts_with('[') || !text.ends_with(']')) return {};
  if (resources) {
    resources->SetLane(lane_);
    const auto fragment = resources->Memory(*record_, MemoryRequest(text.substr(1, text.size()-2),
                                           nlohmann::json::object(), size, space));
    const auto& binding = resources->Binding(fragment.first);
    if (fragment.second == size && binding.expression.empty() && binding.alias_scope.empty())
      return SlotAddressValue(binding);
  }
  if (cluster_source) return {};
  auto address = Address(text);
  if (!address) return {};
  return space == "global" ? graph_.asPointer(address->value, {"", "global", {}, {}}) :
                             graph_.asPointer(address->value, {"", "shared", cta_, {}});
}

// cp.reduce.async.bulk[.relaxed.scope].global.shared::cta.bulk_group[.L2::cache_hint].{add,min,max}.type
// [dst], [src], size: each element of the shared payload combines into the global element at the same
// offset; completion through bulk async-groups (PTX ISA, cp.reduce.async.bulk). The synchronization side
// models each element as an atomic read-modify-write (lowering.cpp bulk_reduce). Value: a Load of the
// payload as elements of the reduction type, then a reduction Store (MemoryAttributes::reduction).
// add on f32 (ideal-real, order-free) and on u32/s32/u64 (modulo 2^w); min/max on u32/s32/u64/s64.
void ValueTemplateExtractor::BulkReduce() {
  const auto& i = *instruction_;
  std::optional<std::string> operation, element;
  std::vector<std::string> spaces;
  std::set<std::string> seen;
  for (const auto& modifier : i.modifiers) {
    if (!seen.insert(modifier).second) { Fail("reduction_operation_unsupported", "Repeated bulk-reduction modifier"); return; }
    if (In(modifier, {"reduce", "async", "bulk", "bulk_group", "L2::cache_hint", "relaxed", "gpu", "sys"})) continue;
    if (In(modifier, {"global", "shared::cta"})) { spaces.push_back(modifier); continue; }
    if (!operation && In(modifier, {"add", "min", "max"})) { operation = modifier; continue; }
    if (!element && In(modifier, {"f32", "u32", "s32", "u64", "s64"})) { element = modifier; continue; }
    Fail("reduction_operation_unsupported", "Unsupported bulk-reduction operation, type or modifier"); return;
  }
  if (!operation || !element || spaces != std::vector<std::string>{"global", "shared::cta"} ||
      (*operation == "add" && *element == "s64") || (*operation != "add" && *element == "f32") ||
      i.operands.size() != (Has(i, "L2::cache_hint") ? 4u : 3u)) {
    Fail("reduction_operation_unsupported", "Unsupported bulk-reduction operation, type or operands"); return;
  }
  const auto type = PtxType(*element);
  const auto bytes = Known(Trim(module_.view(i.operands[2])));
  if (!type || !bytes || *bytes <= 0 || *bytes > UINT32_MAX || *bytes % 16 != 0) {
    Fail("reduction_operation_unsupported", "Bulk-reduction byte count must be a positive constant multiple of 16"); return;
  }
  const auto size = bytes->convert_to<std::uint64_t>();
  const auto destination = LinearBulkEndpoint(0, size, "global", false),
             source = LinearBulkEndpoint(1, size, "shared::cta", false);
  if (!destination || !source) {
    Fail("reduction_operation_unsupported", "Bulk-reduction endpoint requires a resolved allocation and byte range"); return;
  }
  const auto payload = v::ValueType::matrix(type->value.element(), {size / (type->bits / 8)});
  auto data = Add(std::make_unique<v::LoadOp>(payload), {*source}, origin_).result();
  v::MemoryAttributes attributes;
  attributes.reduction = v::MemoryAttributes::Reduction{*operation, type->value.element()};
  Add(std::make_unique<v::StoreOp>(std::move(attributes)), {*destination, data}, origin_);
}

std::optional<v::Value> ValueTemplateExtractor::SpaceAddress(std::string_view operand, std::string_view space,
                                                            std::optional<Expression> extra) {
  const std::string text = Trim(operand);
  if (text.size() < 2 || text.front() != '[' || text.back() != ']') return {};
  const auto split = SplitAddress(std::string_view(text).substr(1, text.size() - 2));
  if (!split) return {};
  auto base = Operand(split->first, U64());
  if (!base || base->type.elements != 1 || base->type.spelling == "pred" ||
      base->type.spelling.starts_with('f') || base->type.spelling.starts_with("bf")) return {};
  if (base->type.value.element().kind() == v::ElementKind::Bit)
    base = Reinterpret(*base, *PtxType("u" + std::to_string(base->type.bits)));
  if (!base) return {};
  const auto add = [&](const Expression& offset) {
    base = Expression{Operation("ptx.address_add", "byte offset", {base->type}, {*base, offset}).result(), base->type};
  };
  if (split->second != 0) add(Constant(base->type, split->second.convert_to<std::string>()));
  if (extra) {
    auto offset = *extra;
    if (offset.type.value != base->type.value)
      offset = Expression{Add(std::make_unique<v::ConvertOp>(base->type.value), {offset.value}, origin_).result(), base->type};
    add(offset);
  }
  v::PointerProperties pointer{"", std::string(space), {}, {}};
  if (space == "shared") pointer.owner_cta = cta_;
  return graph_.asPointer(base->value, pointer);
}

// Tensor-map edits, with the memory effects lowering gives them. TMA consumers
// take their descriptor from the executor's resolution (ResolvedTma); these
// effects keep the descriptor bytes themselves sound for any other reader.
// - tensormap.replace reads and rewrites the 128-byte object at its address.
//   CUtensorMap's layout is opaque, so the rewritten object is an OpaqueValue.
// - tensormap.cp_fenceproxy (warp-aligned) copies it to global memory, each lane
//   its own 4 bytes at 4 * lane.
// An edit this cannot place is unsupported, never a no-op.
void ValueTemplateExtractor::TensorMap() {
  const auto& i = *instruction_;
  constexpr std::uint64_t kBytes = 128;
  const auto text = [&](std::size_t n) { return Trim(module_.view(i.operands.at(n))); };
  const auto bytes = [](std::uint64_t n) { return v::ValueType::matrix(v::ElementType::bit(8), {n}); };
  if (Has(i, "replace")) {
    std::optional<std::string> space;
    if (Has(i, "shared::cta")) space = "shared";
    else if (Has(i, "global")) space = "global";
    if (!Has(i, "tile") || !space || i.operands.size() < 2 || i.operands.size() > 3) {
      Fail("unsupported_tensormap", "Unsupported tensormap.replace form"); Invalidate(); return;
    }
    const auto target = SpaceAddress(text(0), *space, std::nullopt);
    if (!target) {
      Fail("unsupported_tensormap", "tensormap.replace target is not an addressable object"); Invalidate(); return;
    }
    Add(std::make_unique<v::LoadOp>(bytes(kBytes)), {*target}, origin_);
    const auto opaque = Add(std::make_unique<v::OpaqueValueOp>(bytes(kBytes), "tensormap.replace"), {}, origin_).result();
    Add(std::make_unique<v::StoreOp>(), {*target, opaque}, origin_);
    return;
  }
  if (Has(i, "cp_fenceproxy")) {
    const auto size = i.operands.size() == 3 ? Known(text(2)) : std::nullopt;
    if (!Has(i, "global") || !Has(i, "shared::cta") || !Has(i, "aligned") || !size || *size != Integer(kBytes)) {
      Fail("unsupported_tensormap", "Unsupported tensormap.cp_fenceproxy form"); Invalidate(); return;
    }
    const auto binary = [&](v::BinaryOpcode op, v::Value a, v::Value b) {
      return Add(std::make_unique<v::BinaryOp>(op, U32().value), {a, b}, origin_).result();
    };
    const auto lane = binary(v::BinaryOpcode::BitAnd, LinearThread().value, Constant(U32(), "31").value);
    const Expression offset{binary(v::BinaryOpcode::Multiply, lane, Constant(U32(), "4").value), U32()};
    const auto destination = SpaceAddress(text(0), "global", offset), source = SpaceAddress(text(1), "shared", offset);
    if (!destination || !source) {
      Fail("unsupported_tensormap", "tensormap.cp_fenceproxy endpoints are not addressable"); Invalidate(); return;
    }
    const auto data = Add(std::make_unique<v::LoadOp>(bytes(4)), {*source}, origin_).result();
    v::MemoryAttributes descriptor_memory;
    descriptor_memory.interpretation = v::MemoryAttributes::Interpretation::TensorMap;
    Add(std::make_unique<v::StoreOp>(descriptor_memory), {*destination, data}, origin_);
    return;
  }
  Fail("unsupported_tensormap", "Unsupported tensormap operation"); Invalidate();
}

// mbarrier.inval ends the object's lifetime; its location may then serve another purpose (PTX ISA,
// mbarrier.inval), so its 8 bytes are unspecified afterwards. Lowering records the same 8-byte
// shared write (ImmediateStore); here the written value is opaque. Generic addressing is not placed.
void ValueTemplateExtractor::MbarrierInvalidate() {
  const auto& i = *instruction_;
  constexpr std::uint64_t kBytes = 8;
  const auto type = v::ValueType::matrix(v::ElementType::bit(8), {kBytes});
  const bool shared = i.modifiers == std::vector<std::string>{"inval", "shared", "b64"} ||
      i.modifiers == std::vector<std::string>{"inval", "shared::cta", "b64"};
  const auto target = shared && i.operands.size() == 1 ?
      SpaceAddress(module_.view(i.operands[0]), "shared", std::nullopt) : std::nullopt;
  if (!target) {
    Fail("unsupported_mbarrier_invalidation", "mbarrier.inval needs a .shared::cta address of the object");
    Invalidate(); return;
  }
  const auto opaque = Add(std::make_unique<v::OpaqueValueOp>(type, "mbarrier.inval"), {}, origin_).result();
  Add(std::make_unique<v::StoreOp>(), {*target, opaque}, origin_);
}

// The condition under which a cp.async with a data-dependent control copies its whole source and
// whether that is its true value. PTX ISA cp.async: src-size bytes are copied and the rest of
// cp-size zero-filled; a true ignore-src predicate copies none. A source size qualifies when it is a
// select whose arms are each the constant 0 or `bytes`, or again such a select (nested selp, e.g.
// selp(i >= 0, selp(i < n, 16, 0), 0)); its value is then always 0 or `bytes`, and it copies
// exactly when it is nonzero. Anything else is nullopt. O(arms), at most 16 selects deep.
std::optional<std::pair<Expression, bool>> ValueTemplateExtractor::WholeCopyCondition(
    std::string operand, bool predicate, const Integer &bytes) {
  if (predicate) {
    auto ignore = Operand(operand, Pred());
    if (!ignore || ignore->missing_definition) return std::nullopt;
    return std::pair{*ignore, false};
  }
  auto size = Operand(operand, U32());
  if (!size || size->missing_definition) return std::nullopt;
  const auto plain = [](const v::Value& value) {
    return value.isBare();
  };
  // Whether `value` is a select tree whose leaves are the constants 0 or `bytes`.
  std::function<bool(const v::Value&, unsigned)> zero_or_whole = [&](const v::Value& value, unsigned depth) {
    if (!plain(value)) return false;
    const auto& operation = graph_.definingNode(value).operation();
    if (const auto* constant = dynamic_cast<const v::ConstantOp*>(&operation)) {
      const auto literal = constant->pointer() ? std::nullopt : ParseInteger(constant->literal());
      return literal && (*literal == 0 || *literal == bytes);
    }
    if (depth == 0 || !dynamic_cast<const v::SelectOp*>(&operation)) return false;
    const auto arms = graph_.instanceOperands(value);
    return arms.size() == 3 && zero_or_whole(arms[1], depth - 1) && zero_or_whole(arms[2], depth - 1);
  };
  if (!plain(size->value) || !dynamic_cast<const v::SelectOp*>(&graph_.definingNode(size->value).operation()) ||
      !zero_or_whole(size->value, 16))
    return std::nullopt;
  const auto zero = Constant(size->type, "0");
  const Expression copies{Add(std::make_unique<v::CompareOp>(v::ComparePredicate::NotEqual, Pred().value),
                              {size->value, zero.value}, origin_).result(), Pred()};
  return std::pair{copies, true};
}

void ValueTemplateExtractor::AsyncCopy() {
  const auto &i = *instruction_;
  if (i.operands.size() < 3 || i.operands.size() > 4 ||
      !Has(i, "global") || !(Has(i, "shared") || Has(i, "shared::cta"))) {
    Fail("unsupported_async_copy", "Only direct global-to-shared cp.async with fixed byte counts is supported"); return;
  }
  const auto bytes = ParseInteger(Trim(module_.view(i.operands[2])));
  auto source_bytes = bytes;
  // A data-dependent control that copies all or none of the source: the condition and whether
  // its true value copies.
  std::optional<std::pair<Expression, bool>> whole_copy;
  if (i.operands.size() == 4) {
    const auto operand = Trim(module_.view(i.operands[3]));
    source_bytes = Known(operand);
    if (!ParseInteger(operand)) {
      const auto declaration = declarations_.find(Resolve(operand, i.scope));
      if (declaration == declarations_.end() ||
          (declaration->second.bits != 1 && declaration->second.bits != 32)) {
        Fail("unsupported_async_copy", "cp.async source size requires a 32-bit register or predicate"); return;
      }
      if (source_bytes && declaration->second.bits == 1) {
        if (*source_bytes != 0 && *source_bytes != 1) {
          Fail("unsupported_async_copy", "cp.async ignore-source predicate is not Boolean"); return;
        }
        source_bytes = *source_bytes != 0 ? std::optional<Integer>(Integer(0)) : bytes;
      }
      // A lifted region knows no per-thread value (Known), so its controls stay refused.
      if (!source_bytes && bytes && !lifting_) {
        whole_copy = WholeCopyCondition(std::string(operand), declaration->second.bits == 1, *bytes);
        if (whole_copy) source_bytes = bytes;
      }
      // Any other data-dependent size would need a per-byte select(k < src-size, loaded, 0).
      if (!source_bytes) {
        Fail("unsupported_async_copy", "cp.async source size is data-dependent and not either 0 or the copy size; "
             "its zero-filled destination is not modeled in the value analysis"); return;
      }
    }
  }
  if (!bytes || !source_bytes || (*bytes != 4 && *bytes != 8 && *bytes != 16) || *source_bytes < 0 || *source_bytes > *bytes) {
    Fail("unsupported_async_copy", "cp.async size/source-size must be statically determined legal byte counts"); return;
  }
  auto destination = Address(std::string(module_.view(i.operands[0])));
  auto source = *source_bytes ? Address(std::string(module_.view(i.operands[1]))) : std::optional<Expression>{};
  if (!destination || (*source_bytes && !source)) return;
  destination->value = graph_.asPointer(destination->value, {"", "shared", cta_, {}});
  if (source) source->value = graph_.asPointer(source->value, {"", "global", {}, {}});
  const auto count = bytes->convert_to<std::uint32_t>();
  const auto valid_count = source_bytes->convert_to<std::uint32_t>();
  // All or none of the source by a data-dependent control: select(copies, loaded, 0) of the whole
  // payload (the byte payload below, and the zero literal of the suffix). The read is possible, not
  // certain, as lowering models it.
  if (whole_copy) {
    const auto type = v::ValueType::matrix(v::ElementType::bit(8), {count});
    const auto data = Add(std::make_unique<v::LoadOp>(type), {source->value}, origin_).result();
    const auto zero = Add(std::make_unique<v::ConstantOp>(type, "0"), {}, origin_).result();
    const auto& [condition, copies_when_true] = *whole_copy;
    const auto selected = Add(std::make_unique<v::SelectOp>(type),
        {condition.value, copies_when_true ? data : zero, copies_when_true ? zero : data}, origin_).result();
    Add(std::make_unique<v::StoreOp>(), {destination->value, selected}, origin_);
    return;
  }
  // A cp.async has one contiguous source payload, not unrelated byte reads.
  // Keep that payload identity so wider numerical consumers can select its
  // components even when the global address contains a dynamic page index.
  if (valid_count) {
    const auto type=v::ValueType::matrix(v::ElementType::bit(8),{valid_count});
    const auto data=Add(std::make_unique<v::LoadOp>(type),{source->value},origin_).result();
    Add(std::make_unique<v::StoreOp>(),{destination->value,data},origin_);
  }
  // The ISA source-size operand specifies an exact zero-filled suffix, for which no source read is
  // issued: one whole-byte zero literal of its length after the copied prefix, the representation of
  // a TMA tile's zero fill, so that a consumer may read any element range of it.
  if (valid_count < count) {
    auto suffix = *destination;
    if (valid_count) {
      const auto offset = Constant(suffix.type, std::to_string(valid_count));
      suffix = Expression{Operation("ptx.address_add", "", {suffix.type}, {suffix, offset}).result(), suffix.type};
    }
    const auto zero = Add(std::make_unique<v::ConstantOp>(
        v::ValueType::matrix(v::ElementType::bit(8), {count - valid_count}), "0"), {}, origin_).result();
    Add(std::make_unique<v::StoreOp>(), {suffix.value, zero}, origin_);
  }
}

} // namespace
} // namespace sentryward::frontend::ptx
