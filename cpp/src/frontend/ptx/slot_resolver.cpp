#include "slot_resolver.h"
#include "layouts.h"
#include "tensor_maps.h"
#include "value_ir.h"
#include "sentryward/algorithm/memory/symbolic_address_model.h"
#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <limits>
#include <sstream>
namespace sentryward::frontend::ptx {

using Json = nlohmann::json;
namespace {
// `n` as int64, or nothing when it does not fit.
std::optional<std::int64_t> Int64(const Integer &n) {
  if (n < INT64_MIN || n > INT64_MAX) return std::nullopt;
  return n.convert_to<std::int64_t>();
}
// The offset of a bounded pointer (tensor_properties), or nothing when a value
// does not fit int64.
std::optional<AbstractAffine> AffineOffset(const AffineForm &form, const Integer &displacement) {
  const auto constant = Int64(form.constant + displacement);
  if (!constant) return std::nullopt;
  AbstractAffine result{*constant, {}};
  for (const auto &[atom, coefficient] : form.terms) {
    const auto factor = Int64(coefficient), offset = Int64(atom.byte_offset);
    const auto lower = Int64(atom.lower), upper = Int64(atom.upper);
    if (!factor || !offset || !lower || !upper) return std::nullopt;
    result.terms.push_back({atom.object, atom.element_type, *offset, *factor, atom.function, *lower, *upper});
  }
  return result;
}
// The address-model expression of that offset: constant + coefficient x element lookups (an
// element function's lookup carries its object and bounds).
Json AffineOffsetJson(const AbstractAffine &affine) {
  Json operands = Json::array({affine.constant});
  for (const auto &term : affine.terms) {
    Json lookup{{"operator", "gather"}, {"args", Json::array({term.offset})}};
    if (term.function.empty()) {
      lookup["symbol"] = algorithm::TensorPropertySymbol(term.object, term.element_type);
    } else {
      lookup["symbol"] = algorithm::TensorPropertyFunctionSymbol(term.object, term.element_type, term.function);
      lookup["object"] = term.object;
      lookup["lower"] = term.lower;
      lookup["upper"] = term.upper;
    }
    operands.push_back({{"operator", "mul"}, {"operands", Json::array({std::move(lookup), term.coefficient})}});
  }
  return Json{{"operator", "add"}, {"operands", std::move(operands)}};
}
// The places of a tile's abstract global segments in their regions (TmaRegionPlace), from the
// resolved descriptor: a segment's first byte from its region's first byte is the sum over the
// region's dimensions of its box position x stride (a gather row: its column only). A segment
// is contiguous in the tensor when every box dimension it wraps continues one element on, which
// is checked per wrap level. A coordinate `c` along a dimension is inside when the dimension's
// global extent is known and `c` is known (the decode then makes its out-of-bounds elements
// zero-fill segments) or a bounded integer with 0 <= c and c + box <= global (a gather row's box
// is one row); with an unknown extent the decode decides no bound. A region is in bounds when all
// its coordinates are inside; a gather row whose column is not inside has no offset (only its
// row may be out of bounds). No offsets without integer strides or element size, or for
// packed tiles. O(rank) per region and per segment.
std::function<std::optional<TmaRegionPlace>(const TmaTransferSegment &)>
TmaRegionPlaces(const Json &descriptor, bool gather, const std::vector<bool> &symbolic,
                const std::vector<std::optional<std::pair<Integer, Integer>>> &ranges) {
  const auto strides = descriptor.value("coordinate_strides_bytes", Json());
  const auto box = descriptor.value("box_shape", Json());
  const auto global = descriptor.value("global_shape", Json());
  const auto element = descriptor.value("element_bytes", Json());
  const auto integers = [](const Json &values) {
    return values.is_array() && std::all_of(values.begin(), values.end(),
                                            [](const Json &v) { return v.is_number_integer(); });
  };
  const bool packed = descriptor.contains("packed_element_bits") && !descriptor["packed_element_bits"].is_null();
  if (packed || !integers(strides) || !integers(box) || !element.is_number_integer() ||
      strides.size() != box.size() || (gather && box.size() != 2) || JsonInteger(element) <= 0)
    return [](const TmaTransferSegment &) { return std::nullopt; };
  const std::size_t rank = box.size();
  // Coordinate k along dimension d, a gather row's along dimension 1 with a one-row box.
  const auto inside = [&](std::size_t coordinate, std::size_t dim) {
    const bool extent_known = global.is_array() && global.size() == rank && global[dim].is_number_integer();
    if (coordinate >= symbolic.size() || !symbolic[coordinate]) return extent_known;
    const auto &range = ranges.at(coordinate);
    const Integer extent = gather && dim == 1 ? Integer(1) : JsonInteger(box[dim]);
    return range && extent_known && range->first >= 0 && range->second + extent <= JsonInteger(global[dim]);
  };
  // Region r's coordinate along dimension d: coordinate d, or a gather row's {0, 1 + r}.
  std::array<bool, 4> in_bounds{};
  for (std::size_t region = 0; region < (gather ? 4 : 1); ++region) {
    bool all = true;
    for (std::size_t dim = 0; dim < rank; ++dim) all = all && inside(gather && dim == 1 ? 1 + region : dim, dim);
    in_bounds[region] = all;
  }
  const bool column = !gather || inside(0, 0);
  return [=](const TmaTransferSegment &segment) -> std::optional<TmaRegionPlace> {
    TmaRegionPlace place{gather ? segment.gather_row : 0, std::nullopt,
                         in_bounds.at(gather ? segment.gather_row : 0)};
    const Integer width = JsonInteger(element);
    if (!column || segment.logical_offset % width != 0 || segment.bytes % width != 0 || !segment.bytes)
      return place;
    const Integer first = Integer(segment.logical_offset) / width,
                  last = first + Integer(segment.bytes) / width - 1;
    // A gather row's box is {box[0], 4}: its column is its only position in the row's region.
    const std::size_t dims = gather ? 1 : rank;
    // Not contiguous: whole box rows of a region in bounds (a row is dimension 0, contiguous when
    // its element stride is the element size), each at its own place; the places must be an
    // arithmetic progression (one row stride). O(rows x rank), only for such segments.
    const auto row_places = [&]() -> std::optional<TmaRegionPlace::Rows> {
      const Integer row = JsonInteger(box[0]);
      if (gather || !place.in_bounds || rank < 2 || JsonInteger(strides[0]) != width || row <= 0 ||
          first % row != 0 || (last + 1) % row != 0)
        return std::nullopt;
      const Integer begin = first / row, count = (last + 1) / row - begin;
      if (count < 2 || count > 65536) return std::nullopt;
      const auto at = [&](const Integer &q) {
        Integer offset = 0, period = 1;
        for (std::size_t dim = 1; dim < rank; ++dim) {
          const Integer extent = JsonInteger(box[dim]);
          offset += q / period % extent * JsonInteger(strides[dim]);
          period *= extent;
        }
        return offset;
      };
      const Integer base = at(begin), step = at(begin + 1) - base;
      if (base < 0 || step < row * width) return std::nullopt;
      for (Integer q = begin + 2; q < begin + count; ++q)
        if (at(q) != base + (q - begin) * step) return std::nullopt;
      const Integer end = base + (count - 1) * step + row * width;
      if (end > Integer(std::numeric_limits<std::uint64_t>::max())) return std::nullopt;
      return TmaRegionPlace::Rows{base.convert_to<std::uint64_t>(), (row * width).convert_to<std::uint64_t>(),
                                  step.convert_to<std::uint64_t>(), count.convert_to<std::uint64_t>()};
    };
    Integer offset = 0, period = 1, spanned = 0;
    for (std::size_t dim = 0; dim < dims; ++dim) {
      const Integer extent = JsonInteger(box[dim]), stride = JsonInteger(strides[dim]);
      // Wrapping dimension `dim` (its lower dimensions restart) moves stride - spanned bytes.
      if (dim && last / period != first / period && stride - spanned != width) {
        place.rows = row_places();
        return place;
      }
      offset += first / period % extent * stride;
      spanned += (extent - 1) * stride;
      period *= extent;
    }
    if (last / period != first / period || offset > Integer(std::numeric_limits<std::uint64_t>::max()))
      return place;
    place.offset = offset.convert_to<std::uint64_t>();
    return place;
  };
}
} // namespace
SlotResolver::SlotResolver(Resources &core, SlotConfig config)
    : core_(core), config_(std::move(config)) {}
SlotResolver::~SlotResolver() = default;
namespace {
// The outcome of one resolution: `body` runs inside one try; any exception is
// stored with the steps appended so far as the prefix.
// `body` returns the terminal as a prvalue, which initializes the outcome's
// terminal in place (the fallback is read after it, in list order).
template <class T, class Body>
SlotOutcome<T> Resolve(std::vector<SlotStep> &steps, FallbackUse &fallback, Body &&body) {
  try {
    return {{}, body(), fallback};
  } catch (const SemanticError &error) {
    return {std::move(steps), SlotError{error.code, std::current_exception()}, fallback};
  } catch (...) {
    return {std::move(steps), SlotError{{}, std::current_exception()}, fallback};
  }
}
// A footprint terminal built in place: ResolvedFootprint's members from `args`.
template <class... Args> SlotTerminal<ResolvedFootprint> Footprint(Args &&...args) {
  return SlotTerminal<ResolvedFootprint>(std::in_place_index<0>, std::forward<Args>(args)...);
}
} // namespace
SlotOutcome<ResolvedFootprint> SlotResolver::Memory(const RecordView &e, const MemoryRequest &request) {
  const FactSource::SlotScope slot(core_.facts);
  std::vector<SlotStep> prefix;
  auto fallback = FallbackUse::None;
  auto outcome = Resolve<ResolvedFootprint>(prefix, fallback,
                                            [&] { return MemoryBody(e, request, prefix, fallback); });
  // A successful resolution keeps its prefix (the fallback's base binding).
  if (!prefix.empty()) outcome.prefix = std::move(prefix);
  if (core_.facts.recording()) [[unlikely]] {
    const SlotQuery slot_query{{config_.consumer, core_.id_}, e, &request, nullptr, core_.active_lane_};
    core_.facts.Note(query::SlotMemory{&slot_query, &outcome});
  }
  return outcome;
}
SlotOutcome<ResolvedTma> SlotResolver::Tma(const RecordView &e, const TmaRequest &request) {
  const FactSource::SlotScope slot(core_.facts);
  std::vector<SlotStep> steps;
  auto fallback = FallbackUse::None;
  auto outcome = Resolve<ResolvedTma>(steps, fallback, [&] {
    auto resolved = TmaBody(e, request, steps, fallback);
    resolved.steps = std::move(steps);
    return SlotTerminal<ResolvedTma>(std::move(resolved));
  });
  if (core_.facts.recording()) [[unlikely]] {
    const SlotQuery slot_query{{config_.consumer, core_.id_}, e, nullptr, &request, core_.active_lane_};
    core_.facts.Note(query::SlotTma{&slot_query, &outcome});
  }
  return outcome;
}
ConstantStep SlotResolver::MemoryResource(std::string id, std::uint64_t offset,
                                          std::uint64_t bytes) {
  if(const auto cached=memory_resources_.find(id);cached!=memory_resources_.end()) {
    const auto& info=cached->second;
    if(info.extent && (offset>*info.extent || bytes>*info.extent-offset))
      throw SemanticError("pointer_out_of_bounds", "access exceeds captured pointer allocation");
    if(offset>UINT64_MAX-info.base)
      throw SemanticError("invalid_memory_range", "allocation offset overflows");
    return core_.BindStep(info.space,info.object,offset+info.base,bytes,{});
  }
  const auto &facts = core_.facts;
  auto &records = core_.records_;
  auto it = records.find(id);
  if(it==records.end()) {
    // Value address provenance uses allocation identity; execution contracts
    // may use a distinct resource handle. Resolve that alias once, retaining
    // the original resource's extent validation. Never choose ambiguously or
    // reinterpret a nonzero suballocation pointer as the allocation base.
    std::vector<std::string> aliases;
    for(const auto& pointer:facts.launch().pointer_parameters()) {
      const auto candidate=records.find(pointer.resource);
      if(candidate==records.end() || !candidate->second.contains("allocation"))continue;
      const auto& allocation=candidate->second.at("allocation");
      if(allocation.value("resolution",std::string{})!="concrete" ||
          allocation.value("object",std::string{})!=id ||
          allocation.value("base_byte_offset",Json(0))!=Json(0))continue;
      if(std::find(aliases.begin(),aliases.end(),pointer.resource)==aliases.end())
        aliases.push_back(pointer.resource);
    }
    if(!aliases.empty()) {
      // Several pointers may name one allocation at its base (a tensor and a view of it, such as V and its
      // transpose Vt). They denote the same bytes: require one space, object and base, and check accesses
      // against the smallest captured extent. Different spaces or bases stay ambiguous.
      for(const auto& alias:aliases)(void)MemoryResource(alias,0,0);
      auto info=memory_resources_.at(aliases.front());
      for(const auto& alias:aliases) {
        const auto& other=memory_resources_.at(alias);
        if(other.space!=info.space || other.object!=info.object || other.base!=info.base)
          throw SemanticError("ambiguous_memory_resource","Multiple pointer resources name allocation "+id);
        if(other.extent)info.extent=info.extent?std::min(*info.extent,*other.extent):*other.extent;
      }
      memory_resources_.emplace(id,std::move(info));
      return MemoryResource(id,offset,bytes);
    }
  }
  if (it == records.end() || it->second.value("kind", "") != "memory")
    throw SemanticError("unknown_memory_resource",
                        "unknown memory resource " + id);
  const auto &r = it->second;
  bool pointer = false;
  std::optional<std::uint64_t> extent;
  for (const auto &p : facts.launch().pointer_parameters())
    if (p.resource == id) {
      pointer = true;
      if(p.extent_bytes)extent=extent?std::min(*extent,*p.extent_bytes):*p.extent_bytes;
      if (p.extent_bytes &&
          (offset > *p.extent_bytes || bytes > *p.extent_bytes - offset))
        throw SemanticError("pointer_out_of_bounds",
                            "access exceeds captured pointer allocation");
    }
  auto allocation = r.value("allocation", Json::object());
  std::string object = id;
  std::uint64_t base=0;
  if (!allocation.empty()) {
    if (allocation.value("resolution", "") != "concrete" ||
        !allocation.contains("base_byte_offset") ||
        !allocation.contains("object"))
      throw SemanticError("unresolved_footprint",
                          "resource has no concrete allocation");
    object = allocation["object"].get<std::string>();
    base = Unsigned(JsonInteger(allocation["base_byte_offset"]),
                         "allocation base");
    if (offset > UINT64_MAX - base)
      throw SemanticError("invalid_memory_range",
                          "allocation offset overflows");
    offset += base;
  } else if (!pointer)
    throw SemanticError("unresolved_footprint",
                        "resource has symbolic allocation");
  const auto space=r.value("space", "generic");
  auto result=core_.BindStep(space, object, offset, bytes, {});
  memory_resources_.emplace(std::move(id),MemoryResourceInfo{space,std::move(object),base,extent});
  return result;
}
std::optional<Json> SlotResolver::ExtractAddress(const RecordView &e, std::string_view operand) {
  // The extractor's graph and memos follow its query order: a worker leaves the query to the consumer.
  FactSource::RequireSerial();
  if (!address_values_) address_values_ = std::make_unique<AddressValueExtractor>(core_.facts, core_.frame);
  return address_values_->Extract(*core_.active_lane_, e, operand, [this](LaneRef lane, DynamicKey key) {
    const auto previous = core_.active_lane_;
    core_.SetLane(lane);
    const auto result = core_.Definition(key, true);
    core_.SetLane(*previous);
    return result;
  });
}
namespace {
// Known bits (value, mask) of a `bits`-wide sum a + b + carry (carry 0 or 1), exact over all values
// the operands' known bits allow: a result bit is known where both operand bits and the incoming
// carry are known (the carry is known from the minimum and maximum sums). As LLVM's
// KnownBits::computeForAddCarry. O(1).
Resources::KnownBits AddKnownBits(Resources::KnownBits a, Resources::KnownBits b, unsigned bits, bool carry) {
  const std::uint64_t full = bits >= 64 ? UINT64_MAX : (std::uint64_t(1) << bits) - 1;
  const auto a_one = a.first & a.second & full, a_zero = ~a.first & a.second & full;
  const auto b_one = b.first & b.second & full, b_zero = ~b.first & b.second & full;
  const auto max_sum = ((~a_zero & full) + (~b_zero & full) + (carry ? 1 : 0)) & full;
  const auto min_sum = (a_one + b_one + (carry ? 1 : 0)) & full;
  const auto carry_zero = ~(max_sum ^ a_zero ^ b_zero) & full;
  const auto carry_one = (min_sum ^ a_one ^ b_one) & full;
  const auto known = (a_zero | a_one) & (b_zero | b_one) & (carry_zero | carry_one) & full;
  return {min_sum & known, known};
}
// Known bits of a product: exact when both factors are known, a shift when one factor is a known
// power of two, else the known low zero bits (trailing zeros add). O(1).
Resources::KnownBits MulKnownBits(Resources::KnownBits a, Resources::KnownBits b, unsigned bits) {
  const std::uint64_t full = bits >= 64 ? UINT64_MAX : (std::uint64_t(1) << bits) - 1;
  if ((a.second & full) == full && (b.second & full) == full) return {(a.first * b.first) & full, full};
  for (const auto &[x, y] : {std::pair{a, b}, std::pair{b, a}})
    if ((x.second & full) == full && x.first && !(x.first & (x.first - 1))) {
      const auto shift = unsigned(std::countr_zero(x.first & full));
      if (shift >= bits) return {0, full};
      return {(y.first << shift) & full, ((y.second << shift) | ((std::uint64_t(1) << shift) - 1)) & full};
    }
  const auto low_zeros = [&](Resources::KnownBits k) {
    const auto zero = ~k.first & k.second & full;
    return unsigned(std::countr_one(zero));
  };
  const auto zeros = std::min(bits, low_zeros(a) + low_zeros(b));
  return {0, zeros >= 64 ? full : ((std::uint64_t(1) << zeros) - 1) & full};
}
// Whether executing `i` may write .local memory (the executor's MayWriteLocal, execution_impl.hpp):
// a write or atomic in the .local or generic space, or an unclassified memory or asynchronous form.
bool MayWriteLocalMemory(const Instruction &i) {
  const auto &s = i.semantics;
  if (i.control == "call") return true;
  if (!s.memory_space) return s.operation == "unsupported" && (s.memory_effect || s.asynchronous);
  return (*s.memory_space == "local" || *s.memory_space == "generic") && s.memory_mode && *s.memory_mode != "read";
}
// The elements of a vector operand ({a, b}), or the operand itself.
std::vector<std::string> VectorParts(std::string_view text) {
  auto t = Trim(text);
  std::string_view view(t);
  if (view.starts_with('{') && view.ends_with('}')) view = view.substr(1, view.size() - 2);
  std::vector<std::string> parts;
  while (true) {
    const auto comma = view.find(',');
    parts.push_back(Trim(view.substr(0, comma)));
    if (comma == std::string_view::npos) break;
    view = view.substr(comma + 1);
  }
  return parts;
}
// [reg + imm] -> (reg, imm); nothing for other forms.
std::optional<std::pair<std::string, Integer>> AddressOf(std::string_view operand) {
  auto token = Trim(operand);
  if (!(token.starts_with('[') && token.ends_with(']'))) return std::nullopt;
  token = Trim(std::string_view(token).substr(1, token.size() - 2));
  if (auto split = SplitAddress(token)) return std::pair{std::string(split->first), split->second};
  return std::pair{token, Integer(0)};
}
} // namespace
// The window owner of a generic pointer whose definition chain (mov / cvt / add / sub with a known
// displacement, as GenericOwner walks it) reaches a 64-bit load from a thread's .local memory. The
// load reads back the bytes of the last earlier write of this lane that may reach .local memory;
// when that write is a plain st of whole 8-byte elements to the same .local allocation that covers
// the loaded bytes exactly, the loaded value is the stored element (the executor's .local slot
// rule, execution_data.hpp), so its owner is the stored operand's owner at the store. Any other
// write that may reach the bytes (an unknown address, a partial overlap, an atomic, an opaque
// region or a call) declines. Each answer is cached per defining record for the active lane.
// Cost: the lane's positions are scanned once per lane path for writes that may reach .local
// memory; a query visits only those writes before the load, newest first, until one overlaps.
std::optional<std::uint32_t> SlotResolver::LocalPointerOwner(const RecordView &e, std::string_view token,
                                                             unsigned depth) {
  if (depth > 16 || !core_.active_lane_) return std::nullopt;
  const auto &facts = core_.facts;
  const auto *origin = facts.Origin(e, Trim(token));
  if (!origin) return std::nullopt;
  const auto key = *origin;
  if (local_owner_lane_ != core_.active_lane_) {
    local_owners_.clear();
    local_owner_lane_ = core_.active_lane_;
  }
  if (const auto hit = local_owners_.find(key); hit != local_owners_.end()) return hit->second;
  local_owners_[key] = std::nullopt; // a cycle declines
  const auto found = core_.Definition(key);
  if (!found) return std::nullopt;
  const auto def = *found;
  const auto &i = facts.function().instructions.at(def.instruction_id());
  const auto ops = OperandTexts(facts.module(), i);
  const auto owner = [&](std::string_view t) -> std::optional<std::uint32_t> {
    if (auto o = core_.GenericOwner(def, t)) return o;
    return LocalPointerOwner(def, t, depth + 1);
  };
  const auto has = [&](std::string_view m) { return std::find(i.modifiers.begin(), i.modifiers.end(), m) != i.modifiers.end(); };
  std::optional<std::uint32_t> result;
  if (i.opcode == "ld") {
    result = LocalLoadOwner(def, i, ops, depth);
  } else if ((i.opcode == "mov" || i.opcode == "cvt") && ops.size() == 2 && (has("b64") || has("u64") || has("s64"))) {
    result = owner(ops[1]);
  } else if ((i.opcode == "add" || i.opcode == "sub") && ops.size() == 3) {
    const auto left = owner(ops[1]), right = owner(ops[2]);
    if (left.has_value() != right.has_value() && (left || i.opcode != "sub") &&
        ScalarInteger(core_.Value(def, ops[left ? 2 : 1])))
      result = left ? left : right;
  }
  local_owners_[key] = result;
  return result;
}
// The exact .local store that a load of `bytes` bytes at `def` (instruction `i`, operands `ops`)
// reads back: the last earlier record of the active lane that may write .local memory, when it is a
// plain store of whole `bytes`-byte elements to the same .local allocation covering the loaded bytes;
// its record and the stored element's operand text. A store at an unknown address, a partial
// overlap, an atomic, an opaque region or a call: none. Stores through pointers of other spaces are
// skipped. The executor's own .local slot rule (execution_data.hpp).
std::optional<std::pair<RecordView, std::string>> SlotResolver::LocalReachingStore(
    const RecordView &def, const Instruction &i, const std::vector<std::string> &ops, std::uint32_t bytes) {
  const auto &facts = core_.facts;
  const auto &space = i.semantics.memory_space;
  if (i.predicate || !space || (*space != "local" && *space != "generic") || ops.size() != 2 ||
      i.destinations.size() != 1 || i.memory_width != std::optional<std::uint32_t>(bytes))
    return std::nullopt;
  const auto address = AddressOf(ops[1]);
  if (!address) return std::nullopt;
  const auto pointer_value = core_.Value(def, address->first);
  const auto *pointer = std::get_if<AllocationPointer>(&pointer_value);
  if (!pointer || !pointer->resource.starts_with("local:")) return std::nullopt;
  const Integer at = pointer->offset + address->second;
  const auto lane = *core_.active_lane_;
  const auto path = facts.Path(lane);
  const auto &executions = core_.occurrence_indices_[path].executions;
  const auto here = executions.find(def.Key());
  if (here == executions.end()) return std::nullopt;
  auto &writes = local_writes_[path];
  if (writes.indexed > facts.Size(lane)) writes = {};
  for (; writes.indexed < facts.Size(lane); ++writes.indexed) {
    const auto meta = facts.Meta({lane, writes.indexed});
    const auto &w = facts.function().instructions.at(meta.instruction_id());
    bool may = MayWriteLocalMemory(w);
    for (const auto skipped : meta.opaque_compute_diamond_indices())
      may = may || MayWriteLocalMemory(facts.function().instructions.at(skipped));
    if (may) writes.positions.push_back(writes.indexed);
  }
  auto it = std::lower_bound(writes.positions.begin(), writes.positions.end(), here->second);
  while (it != writes.positions.begin()) {
    --it;
    const auto meta = facts.Meta({lane, *it});
    if (meta.predicate_value() == false) continue;
    const auto &w = facts.function().instructions.at(meta.instruction_id());
    if (!meta.opaque_compute_diamond_indices().empty() || w.opcode != "st" || w.predicate || !w.memory_width)
      return std::nullopt;
    const auto store = core_.Definition(meta.Key());
    if (!store) return std::nullopt;
    const auto wops = OperandTexts(facts.module(), w);
    if (wops.size() != 2) return std::nullopt;
    const auto target = AddressOf(wops[0]);
    if (!target) return std::nullopt;
    const auto stored_at = core_.Value(*store, target->first);
    const auto *place = std::get_if<AllocationPointer>(&stored_at);
    if (!place) {
      // A generic store through a pointer of another state space does not reach .local memory.
      const bool elsewhere = std::holds_alternative<ParameterPointer>(stored_at) ||
          std::holds_alternative<ClusterSharedPointer>(stored_at);
      if (w.semantics.memory_space == std::optional<std::string>("generic") && elsewhere) continue;
      return std::nullopt;
    }
    if (!place->resource.starts_with("local:")) {
      if (w.semantics.memory_space == std::optional<std::string>("generic")) continue;
      return std::nullopt;
    }
    if (place->resource != pointer->resource) continue; // distinct .local objects
    const Integer begin = place->offset + target->second, width = *w.memory_width;
    if (begin + width <= at || at + bytes <= begin) continue;
    const auto parts = VectorParts(wops[1]);
    if (parts.empty() || width % Integer(parts.size()) != 0 || width / Integer(parts.size()) != bytes ||
        at < begin || (at - begin) % bytes != 0 || at + bytes > begin + width)
      return std::nullopt;
    return std::pair{*store, parts[((at - begin) / bytes).convert_to<std::size_t>()]};
  }
  return std::nullopt;
}
std::optional<std::uint32_t> SlotResolver::LocalLoadOwner(const RecordView &def, const Instruction &i,
                                                          const std::vector<std::string> &ops, unsigned depth) {
  const auto store = LocalReachingStore(def, i, ops, 8);
  if (!store) return std::nullopt;
  const auto &element = store->second;
  if (!element.starts_with('%')) return std::nullopt;
  if (auto o = core_.GenericOwner(store->first, element)) return o;
  return LocalPointerOwner(store->first, element, depth + 1);
}
// Known bits (value, mask) of `token`, `bits` wide, at record `e` of the active lane: a constant
// value, or its definition's rule over its operands' known bits:
// - mov (plain, or packing / unpacking a {a, b} vector), cvt between integer widths, not, and / or /
//   xor, shl / shr by a known amount, selp (both arms' common bits unless the predicate is known),
//   add / sub / mul.lo / mad.lo (AddKnownBits, MulKnownBits), max / min (the result is one operand:
//   their common bits);
// - shfl.sync.bfly.b32 with a known lane mask, clamp 31 and the literal full member mask: the source
//   operand's bits at the same instruction occurrence of the partner lane (lane ^ mask): every
//   execution of such a shfl.sync is one collective of the whole warp, so the occurrences pair up;
// - ld.local of an exactly stored element: the stored operand's bits at that store
//   (LocalReachingStore, the executor's .local slot rule).
// Anything else, a predicated-off or missing definition, or a step past the budget: nothing known.
// Memoized per (lane, defining record, operand, width); at most kKnownBitsSteps definitions per
// address (a definition visited or a record scanned is one step). Exact: each rule states only bits
// that hold for every value its operands' bits allow.
Resources::KnownBits SlotResolver::AddressKnownBits(const RecordView &e, std::string_view operand, unsigned width) {
  constexpr unsigned kKnownBitsSteps = 65536;
  struct Walk {
    unsigned steps = 0;
    std::map<std::tuple<std::uint32_t, DynamicKey, std::string, unsigned>, Resources::KnownBits> memo;
    std::map<std::pair<std::uint32_t, std::uint32_t>, LaneRef> lanes;
  } walk;
  const auto &facts = core_.facts;
  for (const auto lane : facts.ProgramLanes()) walk.lanes.emplace(std::pair{facts.Warp(lane), facts.LaneId(lane)}, lane);
  std::function<Resources::KnownBits(const RecordView &, std::string_view, unsigned)> query;
  query = [&](const RecordView &r, std::string_view text, unsigned bits) -> Resources::KnownBits {
    if (!bits || bits > 64) return {};
    const std::uint64_t full = bits == 64 ? UINT64_MAX : (std::uint64_t(1) << bits) - 1;
    const auto token = Trim(text);
    if (auto n = ScalarInteger(core_.Value(r, token))) return {(*n & Integer(full)).convert_to<std::uint64_t>(), full};
    if (!token.starts_with('%')) return {};
    const auto *origin = facts.Origin(r, token);
    if (!origin || !core_.active_lane_) return {};
    const auto lane = *core_.active_lane_;
    const auto memo_key = std::tuple{lane.index, *origin, std::string(token), bits};
    if (const auto found = walk.memo.find(memo_key); found != walk.memo.end()) return found->second;
    if (++walk.steps > kKnownBitsSteps) return {};
    walk.memo[memo_key] = {};  // a cycle reads nothing known
    auto definition = core_.Definition(*origin);
    if (!definition || definition->predicate_value() != true) return {};
    // A register's origin is forwarded through mov / cvt (Executor::Origins): when the origin's
    // instruction does not write `token`, its own definition is the last record of this lane before
    // `r` that writes it (one step per record scanned).
    const auto writes = [&](const Instruction &w) {
      return std::find(w.destinations.begin(), w.destinations.end(), std::string(token)) != w.destinations.end();
    };
    if (!writes(facts.function().instructions.at(definition->instruction_id()))) {
      const auto &executions = core_.occurrence_indices_[facts.Path(lane)].executions;
      const auto here = executions.find(r.Key()), from = executions.find(*origin);
      if (here == executions.end() || from == executions.end() || from->second >= here->second) return {};
      std::optional<RecordView> own;
      for (auto position = here->second; position-- > from->second;) {
        if (++walk.steps > kKnownBitsSteps) return {};
        const auto meta = facts.Meta({lane, position});
        if (std::find(meta.opaque_compute_register_writes().begin(), meta.opaque_compute_register_writes().end(),
                      std::string(token)) != meta.opaque_compute_register_writes().end())
          return {};
        for (const auto skipped : meta.opaque_compute_diamond_indices())
          if (writes(facts.function().instructions.at(skipped))) return {};
        if (meta.predicate_value() == false || !writes(facts.function().instructions.at(meta.instruction_id()))) continue;
        own = core_.Definition(meta.Key());
        break;
      }
      if (!own || own->predicate_value() != true) return {};
      definition = own;
    }
    const auto &d = facts.function().instructions.at(definition->instruction_id());
    if (d.predicate || Has(d, "cc") || Has(d, "sat")) return {};
    const auto args = OperandTexts(facts.module(), d);
    if (args.empty()) return {};
    const auto type_width = [](const std::string &m) -> unsigned {
      if (m.size() < 2 || (m[0] != 'u' && m[0] != 's' && m[0] != 'b')) return 0;
      const auto n = ParseInteger(std::string_view(m).substr(1));
      return n && *n > 0 && *n <= 64 ? n->convert_to<unsigned>() : 0;
    };
    const auto typed = [&](unsigned w) {
      return Has(d, "b" + std::to_string(w)) || Has(d, "u" + std::to_string(w)) || Has(d, "s" + std::to_string(w));
    };
    const auto get = [&](std::size_t k, unsigned w) { return query(*definition, args.at(k), w); };
    const auto common = [&](Resources::KnownBits a, Resources::KnownBits b) -> Resources::KnownBits {
      const auto known = a.second & b.second & ~(a.first ^ b.first) & full;
      return {a.first & known, known};
    };
    Resources::KnownBits result{};
    const auto dest = Trim(args[0]);
    if (d.opcode == "mov" && args.size() == 2 && dest.starts_with('{') && dest.ends_with('}')) {
      // Unpacking a vector: the destination's slice of the source.
      const auto parts = VectorParts(dest);
      const auto at = std::find(parts.begin(), parts.end(), std::string(token));
      if (at != parts.end() && typed(bits * unsigned(parts.size())) && bits * parts.size() <= 64) {
        const auto source = get(1, bits * unsigned(parts.size()));
        const auto shift = unsigned(at - parts.begin()) * bits;
        result = {(source.first >> shift) & full, (source.second >> shift) & full};
      }
    } else if (dest == token || (dest.starts_with(std::string(token) + "|"))) {
      const auto source = args.size() > 1 ? Trim(args[1]) : std::string();
      if (d.opcode == "mov" && args.size() == 2 && source.starts_with('{') && source.ends_with('}')) {
        const auto parts = VectorParts(source);
        if (!parts.empty() && bits % parts.size() == 0) {
          const unsigned part = bits / unsigned(parts.size());
          std::uint64_t value = 0, known = 0;
          for (std::size_t k = 0; k < parts.size(); ++k) {
            const auto [v, m] = query(*definition, parts[k], part);
            value |= v << (k * part);
            known |= m << (k * part);
          }
          result = {value & full, known & full};
        }
      } else if (d.opcode == "mov" && args.size() == 2 && typed(bits)) {
        result = get(1, bits);
      } else if (d.opcode == "cvt" && args.size() == 2 && d.modifiers.size() == 2 &&
                 type_width(d.modifiers[0]) == bits && type_width(d.modifiers[1])) {
        const auto source_width = type_width(d.modifiers[1]);
        const auto [v, k] = get(1, source_width);
        if (bits <= source_width) result = {v & full, k & full};
        else {
          const auto upper = full ^ (UINT64_MAX >> (64 - source_width));
          const auto sign = std::uint64_t(1) << (source_width - 1);
          if (d.modifiers[1][0] != 's') result = {v, k | upper};
          else result = (k & sign) ? Resources::KnownBits{v | ((v & sign) ? upper : 0), k | upper}
                                   : Resources::KnownBits{v, k};
        }
      } else if (d.opcode == "not" && args.size() == 2 && typed(bits)) {
        const auto [v, k] = get(1, bits);
        result = {~v & k & full, k & full};
      } else if ((d.opcode == "and" || d.opcode == "or" || d.opcode == "xor") && args.size() == 3 && typed(bits)) {
        const auto [a, ka] = get(1, bits);
        const auto [b, kb] = get(2, bits);
        const auto known = (d.opcode == "and" ? (ka & kb) | (ka & ~a) | (kb & ~b)
                            : d.opcode == "or" ? (ka & kb) | (ka & a) | (kb & b) : ka & kb) & full;
        result = {(d.opcode == "and" ? a & b : d.opcode == "or" ? a | b : a ^ b) & known, known};
      } else if ((d.opcode == "shl" || d.opcode == "shr") && args.size() == 3 && typed(bits)) {
        const auto [amount, known_amount] = get(2, 32);
        if (known_amount == UINT32_MAX) {
          const auto shift = unsigned(std::min<std::uint64_t>(amount, bits));
          const auto [v, k] = get(1, bits);
          if (d.opcode == "shl")
            result = shift >= bits ? Resources::KnownBits{0, full}
                                   : Resources::KnownBits{(v << shift) & full, ((k << shift) | ((std::uint64_t(1) << shift) - 1)) & full};
          else {
            const auto upper = shift >= bits ? full : full ^ (full >> shift);
            const auto sign = std::uint64_t(1) << (bits - 1);
            const auto sv = shift >= bits ? 0 : v >> shift, sk = shift >= bits ? 0 : k >> shift;
            if (Has(d, "s" + std::to_string(bits)))
              result = (k & sign) ? Resources::KnownBits{sv | ((v & sign) ? upper : 0), sk | upper}
                                  : Resources::KnownBits{sv, sk};
            else result = {sv, sk | upper};
          }
        }
      } else if (d.opcode == "selp" && args.size() == 4 && typed(bits)) {
        if (const auto p = ScalarInteger(core_.Value(*definition, args[3]))) result = get(*p == 0 ? 2 : 1, bits);
        else result = common(get(1, bits), get(2, bits));
      } else if ((d.opcode == "add" || d.opcode == "sub") && args.size() == 3 && typed(bits)) {
        auto b = get(2, bits);
        if (d.opcode == "sub") b.first = ~b.first;
        result = AddKnownBits(get(1, bits), b, bits, d.opcode == "sub");
      } else if (d.opcode == "mul" && Has(d, "lo") && args.size() == 3 && typed(bits)) {
        result = MulKnownBits(get(1, bits), get(2, bits), bits);
      } else if (d.opcode == "mad" && Has(d, "lo") && args.size() == 4 && typed(bits)) {
        result = AddKnownBits(MulKnownBits(get(1, bits), get(2, bits), bits), get(3, bits), bits, false);
      } else if ((d.opcode == "max" || d.opcode == "min") && args.size() == 3 && typed(bits) &&
                 !Has(d, "relu") && (Has(d, "u" + std::to_string(bits)) || Has(d, "s" + std::to_string(bits)))) {
        result = common(get(1, bits), get(2, bits));
      } else if (d.opcode == "shfl" && Has(d, "bfly") && Has(d, "b32") && bits == 32 && args.size() == 5) {
        // The member mask is the literal full mask, so every execution of this instruction is one
        // collective of all 32 lanes (PTX shfl.sync: every member executes the same shfl.sync): the
        // partner's k-th execution is this lane's k-th, the same DynamicKey.
        const auto mask = ScalarInteger(core_.Value(*definition, args[2]));
        const auto clamp = ScalarInteger(core_.Value(*definition, args[3]));
        const auto members = ParseInteger(Trim(args[4]));
        if (mask && clamp && members && *mask >= 0 && *mask < 32 && (*clamp & 31) == 31 &&
            (*members == Integer(-1) || *members == Integer(UINT32_MAX))) {
          const auto partner = walk.lanes.find({facts.Warp(lane), facts.LaneId(lane) ^ mask->convert_to<std::uint32_t>()});
          if (partner != walk.lanes.end() && partner->second == lane) result = get(1, 32);
          else if (partner != walk.lanes.end()) {
            FactSource::RequireSerial();
            struct Restore {
              Resources &core; LaneRef lane;
              ~Restore() { core.SetLane(lane); }
            } restore{core_, lane};
            core_.SetLane(partner->second);
            if (const auto there = core_.Definition(definition->Key()); there && there->predicate_value() == true)
              result = query(*there, args[1], 32);
          }
        }
      } else if (d.opcode == "ld" && args.size() == 2 && typed(bits) && bits % 8 == 0) {
        if (const auto store = LocalReachingStore(*definition, d, args, bits / 8)) {
          const auto element = store->second;
          if (element.starts_with('%')) result = query(store->first, element, bits);
          else if (const auto n = ParseInteger(element)) result = {(*n & Integer(full)).convert_to<std::uint64_t>(), full};
        }
      }
    }
    result = {result.first & result.second & full, result.second & full};
    walk.memo[memo_key] = result;
    return result;
  };
  return query(e, operand, width);
}
// The div / rem by a concrete zero that `operand` (no value at `e`) depends on. A tag starts at an
// integer div / rem (s / u / b type) whose divisor operand was 0 at that execution (the executor
// gives the result no value) and follows a register to its definition only through rules under which
// the result takes more than one value as the tagged operand ranges over all values of its type, the
// other operands being the values the records hold (each must have one): mov / cvt between integer
// types, neg / not, add / sub / xor with the other operand known (an integer or a pointer), mul.lo /
// mul.wide / mad.lo / mad.wide with the other factor a known integer nonzero in the product's width
// (mad: addend known, or the tagged addend with both factors known), shl / shr by a known amount
// below the width, and with a known mask that is not 0, or with a known mask that is not all ones,
// min / max with a known bound that is not the type's extreme, div by a known nonzero, rem by a known
// divisor of magnitude at least 2. A register that has a value (the executor computed it) is not
// tagged; selp, a predicated or carry/saturating definition, loads and anything else stop the walk.
// The definition lookup is AddressKnownBits' (origins forwarded through mov / cvt). At most
// kSteps definitions per query. Exact: every step keeps the result a non-constant function of the
// unspecified value.
std::optional<std::uint32_t> SlotResolver::DivisionByZeroSource(const RecordView &e, std::string_view operand) {
  constexpr unsigned kSteps = 4096;
  const auto &facts = core_.facts;
  if (!has_integer_division_)
    has_integer_division_ = std::any_of(facts.function().instructions.begin(), facts.function().instructions.end(),
        [](const Instruction &i) { return i.opcode == "div" || i.opcode == "rem"; });
  if (!*has_integer_division_ || !core_.active_lane_) return std::nullopt;
  const auto lane = *core_.active_lane_;
  unsigned steps = 0;
  std::function<std::optional<std::uint32_t>(const RecordView &, std::string_view)> query;
  query = [&](const RecordView &r, std::string_view text) -> std::optional<std::uint32_t> {
    const auto token = Trim(text);
    if (!token.starts_with('%') || ++steps > kSteps) return std::nullopt;
    if (!std::holds_alternative<std::monostate>(core_.Value(r, token))) return std::nullopt;
    const auto *origin = facts.Origin(r, token);
    if (!origin) return std::nullopt;
    auto definition = core_.Definition(*origin);
    if (!definition || definition->predicate_value() != true) return std::nullopt;
    const auto writes = [&](const Instruction &w) {
      return std::find(w.destinations.begin(), w.destinations.end(), std::string(token)) != w.destinations.end();
    };
    if (!writes(facts.function().instructions.at(definition->instruction_id()))) {
      const auto &executions = core_.occurrence_indices_[facts.Path(lane)].executions;
      const auto here = executions.find(r.Key()), from = executions.find(*origin);
      if (here == executions.end() || from == executions.end() || from->second >= here->second) return std::nullopt;
      std::optional<RecordView> own;
      for (auto position = here->second; position-- > from->second;) {
        if (++steps > kSteps) return std::nullopt;
        const auto meta = facts.Meta({lane, position});
        if (std::find(meta.opaque_compute_register_writes().begin(), meta.opaque_compute_register_writes().end(),
                      std::string(token)) != meta.opaque_compute_register_writes().end())
          return std::nullopt;
        for (const auto skipped : meta.opaque_compute_diamond_indices())
          if (writes(facts.function().instructions.at(skipped))) return std::nullopt;
        if (meta.predicate_value() == false || !writes(facts.function().instructions.at(meta.instruction_id()))) continue;
        own = core_.Definition(meta.Key());
        break;
      }
      if (!own || own->predicate_value() != true) return std::nullopt;
      definition = own;
    }
    const auto &d = facts.function().instructions.at(definition->instruction_id());
    if (d.predicate || Has(d, "cc") || Has(d, "sat") || Has(d, "hi")) return std::nullopt;
    const auto args = OperandTexts(facts.module(), d);
    if (args.size() < 2 || Trim(args[0]) != token) return std::nullopt;
    // The integer type (s / u / b and its width) of the instruction; cvt: its destination type.
    unsigned width = 0;
    bool sign = false;
    for (const auto &m : d.modifiers)
      if (m.size() > 1 && (m[0] == 's' || m[0] == 'u' || m[0] == 'b') &&
          std::all_of(m.begin() + 1, m.end(), [](unsigned char c) { return std::isdigit(c); })) {
        width = std::stoul(m.substr(1));
        sign = m[0] == 's';
        break;
      }
    if (!width || width > 64 || std::any_of(d.modifiers.begin(), d.modifiers.end(), [](const std::string &m) {
          return m.size() > 1 && m[0] == 'f' && std::isdigit(static_cast<unsigned char>(m[1]));
        }))
      return std::nullopt;
    const Integer modulus = Integer(1) << width;
    const auto known = [&](std::size_t k) { return ScalarInteger(core_.Value(*definition, args.at(k))); };
    const auto present = [&](std::size_t k) {
      return !std::holds_alternative<std::monostate>(core_.Value(*definition, args.at(k)));
    };
    const auto reduced = [&](Integer v) { v %= modulus; if (v < 0) v += modulus; return v; };
    const auto from = [&](std::size_t k) { return query(*definition, args.at(k)); };
    const auto &op = d.opcode;
    if ((op == "div" || op == "rem") && args.size() == 3) {
      if (const auto divisor = known(2); divisor && reduced(*divisor) == 0) return d.id;
      const auto divisor = known(2);
      if (!divisor) return std::nullopt;
      Integer magnitude = reduced(*divisor);
      if (sign && magnitude >= modulus / 2) magnitude = modulus - magnitude;
      if (op == "div" ? magnitude != 0 : magnitude >= 2) return from(1);
      return std::nullopt;
    }
    if ((op == "mov" || op == "neg" || op == "not") && args.size() == 2) return from(1);
    if (op == "cvt" && args.size() == 2 && d.modifiers.size() == 2) return from(1);
    if ((op == "add" || op == "sub" || op == "xor") && args.size() == 3) {
      if (present(2)) return from(1);
      if (present(1)) return from(2);
      return std::nullopt;
    }
    if ((op == "mul" || op == "mad") && (Has(d, "lo") || Has(d, "wide")) && args.size() == (op == "mul" ? 3u : 4u)) {
      const Integer product = Has(d, "wide") ? (Integer(1) << (2 * width)) : modulus;
      const auto nonzero = [&](std::size_t k) {
        const auto c = known(k);
        if (!c) return false;
        Integer v = *c % product;
        return v != 0;
      };
      if (op == "mad" && !present(3)) {
        if (known(1) && known(2)) return from(3);
        return std::nullopt;
      }
      if (nonzero(2)) return from(1);
      if (nonzero(1)) return from(2);
      return std::nullopt;
    }
    if ((op == "shl" || op == "shr") && args.size() == 3) {
      if (const auto amount = known(2); amount && *amount >= 0 && *amount < width) return from(1);
      return std::nullopt;
    }
    if ((op == "and" || op == "or") && args.size() == 3) {
      for (std::size_t k : {std::size_t(2), std::size_t(1)})
        if (const auto mask = known(k)) {
          const auto m = reduced(*mask);
          if (op == "and" ? m != 0 : m != modulus - 1) return from(k == 2 ? 1 : 2);
        }
      return std::nullopt;
    }
    if ((op == "min" || op == "max") && args.size() == 3 && !Has(d, "relu")) {
      const Integer lowest = sign ? Integer(-(modulus / 2)) : Integer(0);
      const Integer highest = sign ? Integer(modulus / 2 - 1) : Integer(modulus - 1);
      for (std::size_t k : {std::size_t(2), std::size_t(1)})
        if (const auto bound = known(k)) {
          Integer v = reduced(*bound);
          if (sign && v > highest) v -= modulus;
          if (op == "min" ? v != lowest : v != highest) return from(k == 2 ? 1 : 2);
        }
      return std::nullopt;
    }
    return std::nullopt;
  };
  return query(e, operand);
}
void SlotResolver::CheckDivisionByZeroAddress(const RecordView &e, std::string_view operand, std::string_view role) {
  const auto source = DivisionByZeroSource(e, operand);
  if (!source) return;
  const auto &facts = core_.facts;
  const auto &division = facts.function().instructions.at(*source);
  const auto &access = facts.function().instructions.at(e.instruction_id());
  throw SemanticError("division_by_zero_address",
      "the " + std::string(role) + " of this access (PTX line " + std::to_string(access.line) +
          ") depends on the result of " + division.opcode + " at PTX line " + std::to_string(division.line) +
          ", whose divisor is 0 there; PTX: division by zero yields an unspecified value",
      {{"violation_ptx_line", access.line}, {"division_ptx_line", division.line},
       {"operand", std::string(Trim(operand))}, {"role", std::string(role)},
       {"rule", "PTX ISA div / rem: Division by zero yields an unspecified, machine-specific value."}});
}
SlotTerminal<ResolvedFootprint> SlotResolver::MemoryBody(const RecordView &e, const MemoryRequest &request,
                                                         std::vector<SlotStep> &prefix, FallbackUse &fallback) {
  const auto &facts = core_.facts;
  const auto &frame = core_.frame;
  const auto text = request.operand;
  const auto &contract = request.contract;
  const auto bytes = request.bytes;
  auto constant = [](ConstantStep &&step, std::uint64_t size) {
    return Footprint(FootprintKind::Constant, std::move(step), std::nullopt, size);
  };
  auto space = CanonicalSpace(request.space);
  if (space == "shared" || space == "cluster_shared")
    if (auto a = core_.Shared(e, text)) {
      if (space == "shared" && a->first != frame.self())
        throw SemanticError("shared_cta_owner",
                            "CTA local address points to another CTA");
      if (a->second + bytes > (1ull << 32))
        throw SemanticError("invalid_shared_range", "shared range outside u32");
      return constant(core_.BindStep("shared", "physical.shared.cta.0", a->second, bytes, a->first),
                      bytes);
    }
  auto token = Trim(text);
  if (token.starts_with('[') && token.ends_with(']'))
    token = Trim(std::string_view(token).substr(1, token.size() - 2));
  auto split = SplitAddress(token);
  std::string base = split ? split->first : token;
  Integer displacement = split ? split->second : Integer(0);
  auto v = core_.Value(e, base);
  // A generic pointer's window owner: GenericOwner's chain, and only when it finds none, the
  // chain through an exact .local store and load (LocalPointerOwner).
  const auto GenericOrLocalOwner = [&](const RecordView &r, std::string_view t) -> std::optional<std::uint32_t> {
    if (auto owner = core_.GenericOwner(r, t)) return owner;
    if (!ScalarInteger(v)) return std::nullopt;
    return LocalPointerOwner(r, t);
  };
  if (space.empty() || space=="generic")
    if (auto owner=GenericOrLocalOwner(e,base))
      if (auto value=ScalarInteger(v)) {
        const auto offset=Unsigned(*value+displacement,"shared generic address",UINT32_MAX);
        if (bytes>(1ULL<<32)-offset) throw SemanticError("invalid_shared_range","shared range outside u32");
        return constant(core_.BindStep("shared","physical.shared.cta.0",offset,bytes,frame.Rank(*owner)),
                        bytes);
      }
  auto region = contract.value("region", Json::object());
  std::string id = contract.value("resource", "");
  // The step's own space (its key's), not the table: the binding interned for
  // it has that space (a stored binding equals its step). A mismatch leaves the
  // step interned.
  auto checked = [&](ConstantStep &&step, std::uint64_t size) {
    auto want = space == "cluster_shared" ? "shared" : space;
    if (!space.empty() && space != "generic" && step.key.space != want) {
      prefix.push_back({std::move(step)});
      throw SemanticError("memory_space_mismatch",
                          "resource space disagrees with instruction");
    }
    return constant(std::move(step), size);
  };
  // A bounded pointer (tensor_properties) is an abstract footprint in its allocation when its
  // whole offset range lies inside the captured extent.
  const auto abstract_footprint = [&](const BoundedPointerValue &bounded)
      -> std::optional<SlotTerminal<ResolvedFootprint>> {
    if (!id.empty() && id != bounded.resource)
      throw SemanticError("pointer_resource_mismatch",
                          "contract disagrees with pointer provenance");
    const Integer lower = bounded.lower + displacement, upper = bounded.upper + displacement;
    // A non-affine offset (offset_identity) has an abstract footprint only by its form in
    // element functions; without one, the fallback below.
    const auto *form = bounded.offset_identity.empty() ? &bounded.offset
                       : bounded.abstract                ? &*bounded.abstract
                                                         : nullptr;
    const bool inside = lower >= 0 && form &&
        (!bounded.extent_bytes || upper + Integer(bytes) <= Integer(*bounded.extent_bytes));
    if (auto affine = inside ? AffineOffset(*form, displacement) : std::nullopt) {
      auto placement = MemoryResource(bounded.resource, 0, 0);
      if (placement.offset == 0) {
        const auto binding = frame.Format(placement.key);
        prefix.push_back({std::move(placement)});
        auto step = core_.BindStep(binding.space, binding.allocation, 0, bytes, {});
        const auto stored = frame.Format(step.key);
        auto expression = Resources::AbstractExpression(stored.space, stored.allocation, stored.alias,
                                                        AffineOffsetJson(*affine), bytes);
        // A table atom's exact offset (the form's value at this CTA's own elements).
        const auto valued = bounded.exact ? Int64(*bounded.exact + displacement) : std::nullopt;
        return Footprint(FootprintKind::Abstract, std::move(step), std::move(expression), bytes,
                         std::move(*affine), valued);
      }
    }
    return std::nullopt;
  };
  if (!region.contains("byte_offset")) {
    // A table-atom pointer (class mode) is the abstract footprint of its form when that one is
    // placeable, so that class admission compares the form up to δ; else its plain pointer.
    if (const auto *pinned = std::get_if<BoundedAllocationPointer>(&v);
        pinned && TableAtom(v) && (space.empty() || space == "global" || space == "generic")) {
      if (auto footprint = abstract_footprint(*pinned->value)) return std::move(*footprint);
      v = PlainValue(v);
    } else if (TableAtom(v)) v = PlainValue(v);
    if (auto p = std::get_if<AllocationPointer>(&v)) {
      if (!id.empty() && id != p->resource)
        throw SemanticError("pointer_resource_mismatch",
                            "contract disagrees with pointer provenance");
      auto offset = Unsigned(p->offset + displacement, "pointer offset");
      if (p->extent_bytes &&
          (offset > *p->extent_bytes || bytes > *p->extent_bytes - offset))
        throw SemanticError("pointer_out_of_bounds", "access beyond captured extent");
      return checked(MemoryResource(p->resource, offset, bytes), bytes);
    }
    if (const auto *pointer = std::get_if<BoundedAllocationPointer>(&v);
        pointer && (space.empty() || space == "global" || space == "generic"))
      if (auto footprint = abstract_footprint(*pointer->value)) return std::move(*footprint);
    if (auto n = std::get_if<Integer>(&v); n && !ParseInteger(base)) {
      auto offset = Unsigned(*n + displacement, "numeric memory address");
      std::vector<std::pair<std::string, std::uint64_t>> matches;
      for (const auto &[key, r] : core_.records_) {
        if (r.value("kind", "") != "memory" || (!id.empty() && id != key))
          continue;
        auto s = CanonicalSpace(r.value("space", ""));
        if (!space.empty() && space != "generic" && s != space)
          continue;
        auto ad = r.value("address", Json::object());
        if (!ad.contains("value") || !ad.contains("bytes"))
          continue;
        auto begin = Unsigned(JsonInteger(ad["value"]), "range begin"),
             size = Unsigned(JsonInteger(ad["bytes"]), "range bytes");
        if (offset >= begin && offset - begin <= size &&
            bytes <= size - (offset - begin))
          matches.emplace_back(key, begin);
      }
      if (!matches.empty()) {
        std::set<std::string> spaces;
        for (const auto &candidate : matches)
          spaces.insert(
              CanonicalSpace(core_.records_.at(candidate.first).value("space", "")));
        if (std::all_of(spaces.begin(), spaces.end(), [](const auto &s) {
              return s == "shared" || s == "cluster_shared";
            })) {
          if (spaces.size() != 1)
            throw SemanticError(
                "ambiguous_memory_address",
                "numeric operand ambiguous between CTA and cluster shared");
          return checked(core_.BindStep(*spaces.begin(), "physical.shared.cta.0", offset, bytes, {}),
                         bytes);
        }
      }
      if (matches.size() > 1)
        throw SemanticError("ambiguous_memory_address",
                            "numeric operand matches multiple allocations");
      if (matches.size() == 1) {
        const auto &[key, begin] = matches[0];
        const auto &r = core_.records_.at(key);
        if (r.contains("allocation") ||
            std::any_of(facts.launch().pointer_parameters().begin(),
                        facts.launch().pointer_parameters().end(),
                        [&key = key](const auto &p) { return p.resource == key; }))
          return checked(MemoryResource(key, offset - begin, bytes), bytes);
        return checked(core_.BindStep(r.value("space", "generic"), key, offset - begin, bytes, {}),
                       bytes);
      }
    }
  }
  if (id.empty()) {
    for (const auto &[key, r] : core_.records_) {
      if (r.value("kind", "") != "memory")
        continue;
      auto ad = r.value("address", Json::object());
      if (ad.value("symbol", "") == base) {
        if (!id.empty())
          throw SemanticError("ambiguous_memory_operand",
                              "operand names multiple resources");
        id = key;
      }
    }
  }
  if (id.empty()) {
    // An address with no value that is a function of a division by zero: undefined behavior.
    if (std::holds_alternative<std::monostate>(v)) CheckDivisionByZeroAddress(e, base, "address");
    if (!core_.active_lane_) throw SemanticError("active_thread_context_missing", "memory operand has no active thread");
    std::optional<Json> value_expression;
    // Every bridge or extractor call precedes every step (see slot_resolver.h).
    if (config_.bridge) {
      fallback = FallbackUse::Bridge;
      // The bridge's index and on-demand value view follow its query order: a worker leaves the
      // query to the consumer.
      FactSource::RequireSerial();
      value_expression = config_.bridge(*core_.active_lane_, e, text);
    } else {
      fallback = FallbackUse::Extractor;
      value_expression = ExtractAddress(e, text);
    }
    if (value_expression && value_expression->contains("allocation") && space == "global") {
      const auto resource = value_expression->at("allocation").get<std::string>();
      // Resolve aliases and explicit allocation placement using the same resource table.
      auto placement = MemoryResource(resource, 0, 0);
      // The base binding's fields, read from its step (which the stored binding equals).
      const auto binding = frame.Format(placement.key);
      const auto binding_offset = placement.offset;
      prefix.push_back({std::move(placement)});
      if (binding_offset == 0) {
        // Abstract over the base binding's formatted strings: the step binds the
        // formatted space and allocation name again, as a resource at offset 0.
        const auto &offset = value_expression->at("offset");
        auto step = core_.BindStep(binding.space, binding.allocation, 0, bytes, {});
        const auto stored = frame.Format(step.key);
        auto expression = Resources::AbstractExpression(stored.space, stored.allocation, stored.alias,
                                                        offset, bytes);
        return Footprint(FootprintKind::Abstract, std::move(step), std::move(expression), bytes);
      }
    }
    // A .shared / .shared::cta address lies in the executing CTA's own shared window (PTX state
    // space .shared::cta): the CTA's window allocation, at the absolute window address as its
    // offset, as a known numeric shared address binds (physical.shared.cta.0 at the window address).
    // Only the allocation becomes known; the offset stays the address expression (an opaque or
    // value-DAG atom), so two accesses of one window that may meet stay unknown in the model.
    // A cluster (.shared::cluster) or generic address may name another CTA's window: not resolved here.
    if (space == "shared") {
      Json offset = value_expression ? value_expression->at("offset")
          : Json{{"operator", "ptx_memory_operand"},
                 {"operands", Json::array({space, frame.Json(frame.self()), facts.Warp(*core_.active_lane_),
                     facts.LaneId(*core_.active_lane_), Json::array({e.instruction_id(), e.occurrence()}), text})}};
      auto step = core_.BindStep("shared", "physical.shared.cta.0", 0, bytes, frame.self());
      const auto stored = frame.Format(step.key);
      auto expression = Resources::AbstractExpression(stored.space, stored.allocation, stored.alias,
                                                      offset, bytes);
      // The address's known bits (a window address is 32 bits wide), from its definition chain in
      // the records (AddressKnownBits), plus the operand's displacement. Recorded next to a copy of
      // the offset it describes (`offset_known_bits`): the address model uses it only while the
      // binding's offset is still that expression (a later rewrite of the offset, e.g. a shift by a
      // constant, drops it), and only for a pair it leaves unknown. Exact: every bit it states holds
      // for every value the executed definitions allow.
      {
        Integer wrapped = displacement % (Integer(1) << 32);
        if (wrapped < 0) wrapped += Integer(1) << 32;
        const auto known = AddKnownBits(AddressKnownBits(e, base, 32),
            {wrapped.convert_to<std::uint64_t>(), UINT32_MAX}, 32, false);
        if (known.second) {
          auto annotated = Json::parse(*expression.expression);
          annotated["offset_known_bits"] = {{"bits", 32}, {"value", known.first}, {"mask", known.second},
                                            {"offset", offset}};
          expression = SerializedExpressionStep(stored.space, annotated.dump(), stored.alias, stored.allocation);
        }
      }
      return Footprint(FootprintKind::Abstract, std::move(step), std::move(expression), bytes);
    }
    Json expression = {{"address", {{"base", nullptr}, {"view", nullptr},
        {"offset", {{"operator", "ptx_memory_operand"},
                    {"operands", Json::array({space, frame.Json(frame.self()), facts.Warp(*core_.active_lane_),
                        facts.LaneId(*core_.active_lane_), Json::array({e.instruction_id(),e.occurrence()}), text})}}}}},
        {"byte_count", bytes}};
    if (value_expression) expression["address"]["offset"] = value_expression->at("offset");
    auto serialized = expression.dump();
    // Braced: the name copy is taken before the expression is moved.
    return Footprint(FootprintKind::Unresolved, std::nullopt,
                     ExpressionStep{space.empty() ? "generic" : space, serialized, {},
                                    std::string("unresolved"), std::move(serialized)},
                     bytes);
  }
  if (!region.contains("byte_offset")) {
    auto ad = core_.records_.at(id).value("address", Json::object());
    if (ad.value("symbol", "") != base)
      throw SemanticError("unresolved_footprint",
                          "no exact resource byte offset");
    region["byte_offset"] = Unsigned(displacement, "symbol displacement");
  }
  Json extent = region.contains("bytes") ? region["bytes"]
                                         : contract.value("bytes", Json(bytes));
  if (!extent.is_number_integer() || extent.is_boolean())
    throw SemanticError("invalid_memory_extent",
                        "memory extent must be a positive integer");
  auto size = Unsigned(JsonInteger(extent), "memory extent");
  if (!size)
    throw SemanticError("invalid_memory_extent",
                        "memory extent must be positive");
  return checked(MemoryResource(
      id, Unsigned(JsonInteger(region["byte_offset"]), "region offset"), size), size);
}
const Json &SlotResolver::TensorMap(const RecordView &e,
                                    std::string_view operand,
                                    const Json &contract, const Json *dynamic_tensor_maps,
                                    std::string &descriptor) const {
  const auto &facts = core_.facts;
  auto text = Trim(operand);
  if (text.starts_with('['))
    text = Trim(std::string_view(text).substr(1));
  auto comma = text.find(',');
  if (comma != text.npos)
    text = Trim(std::string_view(text).substr(0, comma));
  if (text.ends_with(']'))
    text.pop_back();
  auto split = SplitAddress(text);
  auto base = split ? split->first : text;
  Integer displacement = split ? split->second : Integer(0);
  Scalar value = facts.launch().parameter_regions().contains(base)
                     ? Scalar(ParameterPointer{base, 0})
                     : PlainValue(core_.Value(e, base));
  const Json *match = nullptr;
  std::string matched;
  auto explicit_name = contract.value("descriptor", "");
  // A runtime map (published from a tensormap.cp_fenceproxy) has an allocation location and no
  // parameter location. Its versions share the location; the read's recorded copy selects one
  // (RecoverTensorMaps).
  const auto &reads = facts.TensorMapReads();
  const auto thread = core_.ActiveThread();
  const TensorMapRead *read = nullptr;
  if (reads && thread)
    if (const auto found = reads->find({*thread, e.Key()}); found != reads->end()) read = &found->second;
  bool runtime = false;
  // The executor's runtime maps follow the program's own; other consumers have none. Its lookups
  // see each location's current version only.
  for (const auto *maps : {&facts.TensorMaps(), dynamic_tensor_maps}) {
  if (!maps) continue;
  for (auto it = maps->begin(); it != maps->end(); ++it) {
    const auto &d = it.value();
    if (maps == dynamic_tensor_maps && d.value("superseded", false)) continue;
    bool yes = false;
    if (auto p = std::get_if<ParameterPointer>(&value)) {
      if (d.contains("parameter_location")) {
        auto location = d["parameter_location"];
        yes = location.is_array() && location.size() == 2 &&
              location[0] == p->region &&
              JsonInteger(location[1]) == p->offset + displacement;
      }
    } else if (auto p=std::get_if<AllocationPointer>(&value)) {
      if (d.contains("allocation_location")) {
        const auto &location=d["allocation_location"];
        yes=location.is_array() && location.size()==2 && location[0]==p->resource &&
            JsonInteger(location[1])==p->offset+displacement;
      }
    } else if (auto n = std::get_if<Integer>(&value))
      yes = d.contains("address") &&
            JsonInteger(d["address"]) == *n + displacement;
    if (yes && maps == &facts.TensorMaps() && d.contains("allocation_location") && !d.contains("parameter_location")) {
      runtime = true;
      if (read && read->version != it.key()) continue;
    }
    if (yes) {
      if (match)
        throw SemanticError("missing_tma_descriptor",
                            "tensor operand matches multiple maps");
      match = &d;
      matched = it.key();
    }
  }
  }
  if (runtime && reads && !read)
    throw SemanticError("nonconstant_tma_descriptor",
                        "a runtime tensor map is read without a recorded tensor map copy");
  if (match) {
    if (!explicit_name.empty() && explicit_name != matched)
      throw SemanticError("missing_tma_descriptor",
                          "tensor operand conflicts with explicit descriptor");
    descriptor = std::move(matched);
    return *match;
  }
  if (!explicit_name.empty() &&
      facts.TensorMaps().contains(explicit_name)) {
    const auto &d = facts.TensorMaps().at(explicit_name);
    if (!d.contains("parameter_location") && !d.contains("address")) {
      descriptor = "explicit:" + explicit_name;
      return d;
    }
  }
  throw SemanticError("missing_tma_descriptor",
                      "tensor operand has no matching captured map");
}
ResolvedTma SlotResolver::TmaBody(const RecordView &e, const TmaRequest &request,
                                  std::vector<SlotStep> &steps, FallbackUse &fallback) {
  const auto &facts = core_.facts;
  const auto &frame = core_.frame;
  const auto &contract = request.contract;
  const auto store = request.store;
  const auto &i = facts.function().instructions[e.instruction_id()];
  const auto ops = OperandTexts(facts.module(), i);
  static const std::set<std::string> allowed{"async",
                                             "bulk",
                                             "tensor",
                                             "1d",
                                             "2d",
                                             "3d",
                                             "4d",
                                             "5d",
                                             "tile",
                                             "tile::gather4",
                                             "tile::scatter4",
                                             "im2col",
                                             "im2col_no_offs",
                                             "shared::cta",
                                             "shared::cluster",
                                             "global",
                                             "bulk_group",
                                             "mbarrier::complete_tx::bytes",
                                             "cta_group::1",
                                             "cta_group::2",
                                             "multicast::cluster",
                                             "L2::cache_hint"};
  // cp.reduce.async.bulk.tensor (a store whose writes are element-wise reductions): the reduction
  // and its operation; lowering gives the writes their atomic semantics (Tma, lowering).
  static const std::set<std::string> reductions{"add", "min", "max", "inc", "dec", "and", "or", "xor"};
  const bool reduce = store && i.opcode == "cp" && !i.modifiers.empty() && i.modifiers.front() == "reduce";
  std::set<std::string> seen;
  std::vector<std::string> spaces;
  std::uint32_t rank = 0, ranks = 0, operations = 0;
  for (const auto &p : i.modifiers) {
    if (reduce && (p == "reduce" || reductions.contains(p))) {
      if (!seen.insert(p).second) throw SemanticError("tma_opcode_variant", "unsupported TMA modifier");
      operations += reductions.contains(p);
      continue;
    }
    if (!allowed.contains(p) || !seen.insert(p).second)
      throw SemanticError("tma_opcode_variant", "unsupported TMA modifier");
    if (p == "global" || p == "shared::cta" || p == "shared::cluster")
      spaces.push_back(p);
    if (p.size() == 2 && p[1] == 'd' && p[0] >= '1' && p[0] <= '5') {
      rank = p[0] - '0';
      ++ranks;
    }
  }
  const auto completion = store ? "bulk_group" : "mbarrier::complete_tx::bytes";
  const auto other = store ? "mbarrier::complete_tx::bytes" : "bulk_group";
  bool space_ok =
      store ? spaces == std::vector<std::string>{"global", "shared::cta"}
            : (spaces == std::vector<std::string>{"shared::cta", "global"} ||
               spaces == std::vector<std::string>{"shared::cluster", "global"});
  // tile::gather4: a 2D load of four rows, coordinates {column, row0..row3}; tile::scatter4 is its
  // store (PTX ISA 5.5.3.4: the same four one-row bounding boxes, the tile mode's other rules). Both are
  // the four-row form below (`gather`); the direction is `store`.
  const bool scatter = Has(i, "tile::scatter4"), gather = Has(i, "tile::gather4") || scatter;
  // .im2col (loads, with an im2colInfo offset vector after the barrier) and .im2col_no_offs (stores):
  // an im2col tensor map, decoded by DecodeTmaIm2colTransfer.
  const bool im2col = Has(i, "im2col"), im2col_store = Has(i, "im2col_no_offs");
  if (reduce && (operations != 1 || gather || im2col_store))
    throw SemanticError("tma_opcode_variant", "unsupported TMA reduction variant");
  if (!space_ok || ranks != 1 || !Has(i, completion) || Has(i, other) ||
      !Has(i, "async") || !Has(i, "bulk") || !Has(i, "tensor") ||
      (Has(i, "cta_group::1") && Has(i, "cta_group::2")) ||
      (Has(i, "multicast::cluster") &&
       (store || spaces[0] != "shared::cluster")) ||
      (gather && (store != scatter || rank != 2 || Has(i, "tile") || Has(i, "multicast::cluster") ||
                  (Has(i, "tile::gather4") && scatter))) ||
      (im2col && (store || rank < 3 || Has(i, "tile") || gather)) ||
      (im2col_store && (!store || rank < 3 || Has(i, "tile"))))
    throw SemanticError("tma_opcode_variant",
                        "unsupported TMA tiled copy variant");
  const std::size_t n = store ? 2 : 3;
  if (ops.size() != n + im2col + Has(i, "L2::cache_hint") + Has(i, "multicast::cluster"))
    throw SemanticError("tma_opcode_variant", "TMA operand count mismatch");
  for (std::size_t k = 0; k < n; ++k)
    if (!ops[k].starts_with('[') || !ops[k].ends_with(']'))
      throw SemanticError("tma_opcode_variant", "TMA needs bracket operands");
  const auto &tensor = ops[store ? 0 : 1];
  std::string descriptor_key;
  const auto descriptor = ResolveTensorMap(
      TensorMap(e, tensor, contract, request.dynamic_tensor_maps, descriptor_key), rank);
  auto shared = core_.Shared(e, ops[store ? 1 : 0]);
  if (!shared)
    throw SemanticError("unresolved_tma_shared_owner",
                        "TMA shared pointer is not concrete");
  if ((store || spaces[0] == "shared::cta") && shared->first != frame.self())
    throw SemanticError("tma_shared_cta_owner",
                        "local TMA shared pointer resolves to peer");
  std::vector<std::int64_t> origins;
  Json coordinate_expressions = Json::array();
  std::vector<bool> symbolic_coordinates;
  // Per coordinate, its affine form in tensor-property elements (bounded coordinates).
  std::vector<std::optional<AbstractAffine>> affine_coordinates;
  // Per coordinate: a table atom's exact value (class mode), else nullopt.
  std::vector<std::optional<Integer>> exact_coordinates;
  // Per symbolic coordinate that is a bounded integer (tensor_properties), its exact range.
  std::vector<std::optional<std::pair<Integer, Integer>>> ranges;
  bool opaque_coordinate = false;
  auto a = tensor.find('{'), b = tensor.find('}', a);
  if (a == tensor.npos || b == tensor.npos)
    throw SemanticError("tma_opcode_rank", "tensor operand has no coordinates");
  std::istringstream values(tensor.substr(a + 1, b - a - 1));
  std::string coordinate;
  // Whether coordinate `k` (its exact value `c`) keeps the box inside the tensor along its dimension
  // (a gather row: dimension 1 with a one-row box), the global extent known.
  const auto descriptor_global = descriptor.value("global_shape", Json());
  const auto descriptor_box = descriptor.value("box_shape", Json());
  const auto inside_exactly = [&](std::size_t k, const Integer &c) {
    const std::size_t dim = gather ? (k == 0 ? 0 : 1) : k;
    if (!descriptor_global.is_array() || !descriptor_box.is_array() || dim >= descriptor_global.size() ||
        dim >= descriptor_box.size() || !descriptor_global[dim].is_number_integer() ||
        !descriptor_box[dim].is_number_integer())
      return false;
    const Integer extent = gather && dim == 1 ? Integer(1) : JsonInteger(descriptor_box[dim]);
    return c >= 0 && c + extent <= JsonInteger(descriptor_global[dim]);
  };
  while (std::getline(values, coordinate, ',')) {
    const auto token = Trim(coordinate);
    const auto value = core_.Value(e, token);
    // A table atom (class mode) in the s32 range with a form whose box lies inside the tensor is a
    // bounded coordinate (its form, for class admission up to δ); any other one is its plain value
    // (a box partly outside the tensor is decoded exactly, with its zero-fill segments).
    const auto *atom = TableAtom(value) ? std::get_if<BoundedInteger>(&value) : nullptr;
    const bool atom_coordinate = atom && ((*atom)->affine || (*atom)->abstract) && (*atom)->lower >= INT32_MIN &&
        (*atom)->upper <= INT32_MAX && AffineOffset((*atom)->affine ? *(*atom)->affine : *(*atom)->abstract, 0) &&
        inside_exactly(symbolic_coordinates.size(), *(*atom)->exact);
    const auto known = atom_coordinate ? std::nullopt : ScalarInteger(value);
    symbolic_coordinates.push_back(!known);
    // A tensor coordinate is a .s32 operand (PTX ISA cp.async.bulk.tensor, tensorCoords): the
    // register's 32 bits read as signed, whichever congruent representative the executor holds
    // (a u32 register holding 0xFFFFFFFF is the coordinate -1, out of bounds and filled).
    const auto s32 = [](const Integer &v) {
      Integer bits = v & Integer(0xffffffffU);
      if (bits >= (Integer(1) << 31)) bits -= Integer(1) << 32;
      return bits.convert_to<std::int64_t>();
    };
    origins.push_back(known ? s32(*known) : 0);
    exact_coordinates.push_back(atom_coordinate ? std::optional<Integer>(*(*atom)->exact) : std::nullopt);
    affine_coordinates.emplace_back();
    ranges.emplace_back();
    if (known) { coordinate_expressions.push_back(origins.back()); continue; }
    // A table atom's range is its exact value: the region is in bounds exactly in this CTA, and class
    // admission compares that (PutTmaTail), so every member of a class is in bounds alike.
    if (const auto *bounded = std::get_if<BoundedInteger>(&value))
      ranges.back() = atom_coordinate ? std::pair{*(*bounded)->exact, *(*bounded)->exact}
                                      : std::pair{(*bounded)->lower, (*bounded)->upper};
    // A bounded coordinate (tensor_properties) in the s32 range is its exact affine form in
    // element lookups and element functions (the address model's gathers): no extraction.
    if (const auto *bounded = std::get_if<BoundedInteger>(&value);
        bounded && ((*bounded)->affine || (*bounded)->abstract) && (*bounded)->lower >= INT32_MIN &&
        (*bounded)->upper <= INT32_MAX)
      if (auto affine = AffineOffset((*bounded)->affine ? *(*bounded)->affine : *(*bounded)->abstract, 0)) {
        coordinate_expressions.push_back(AffineOffsetJson(*affine));
        affine_coordinates.back() = std::move(*affine);
        continue;
      }
    if (std::holds_alternative<std::monostate>(value)) CheckDivisionByZeroAddress(e, token, "TMA coordinate");
    opaque_coordinate = true;
    if (!core_.active_lane_) throw SemanticError("active_thread_context_missing", "TMA coordinate has no thread");
    // Every extractor call precedes every step (see slot_resolver.h).
    fallback = FallbackUse::Extractor;
    auto expression = ExtractAddress(e, "[" + token + "]");
    // If extraction is unavailable, a fresh occurrence-scoped atom is a sound
    // relaxation. Never conflate independent threads or repeated dynamic reads.
    // Coordinates interpret register bits as signed s32. Keep that identity
    // separate from an unsigned/pointer use of the same underlying value.
    coordinate_expressions.push_back(expression ? Json{{"operator","opaque"},
        {"provenance",Json::array({"tma_signed_s32",expression->at("offset")})}} : Json{
        {"operator","opaque"}, {"provenance",Json::array({"tma_coordinate",frame.Json(frame.self()),
          facts.Warp(*core_.active_lane_),facts.LaneId(*core_.active_lane_),e.instruction_id(),e.occurrence(),token})}});
  }
  if (origins.size() != (gather ? 5u : rank))
    throw SemanticError("tma_opcode_rank",
                        "opcode rank disagrees with coordinates");
  auto dims = frame.cluster_dim();
  TmaTransferOptions options;
  options.symbolic_coordinates = symbolic_coordinates;
  // A gather decodes as the box origin {column, 0} plus its four row coordinates.
  std::vector<std::int64_t> gather_origins;
  if (gather) {
    gather_origins = {origins[0], 0};
    options.symbolic_coordinates = {symbolic_coordinates[0], false};
    options.gather_rows = std::array{origins[1], origins[2], origins[3], origins[4]};
    options.symbolic_rows = {symbolic_coordinates[1], symbolic_coordinates[2],
                             symbolic_coordinates[3], symbolic_coordinates[4]};
  }
  options.shared_base = shared->second;
  options.destination_rank = shared->first.value;
  options.cluster_size = dims[0] * dims[1] * dims[2];
  options.cta_group = Has(i, "cta_group::2") ? 2 : 1;
  options.store = store;
  std::optional<std::uint64_t> barrier_offset;
  if (!store) {
    auto bar = core_.Shared(e, ops[2]);
    if (!bar || bar->second % 8)
      throw SemanticError("invalid_barrier_address",
                          "TMA completion needs aligned concrete barrier");
    options.completion_rank = bar->first.value;
    barrier_offset = bar->second;
    if (options.cta_group == 2) {
      auto token = Trim(std::string_view(ops[2]).substr(1, ops[2].size() - 2));
      auto split = SplitAddress(token);
      auto value = core_.Value(e, split ? split->first : token);
      if (contract.contains("completion_cta_rank")) {
        auto ev = contract.value("completion_owner_evidence", Json::array());
        if (ev.empty() || !ev.is_array() ||
            std::any_of(ev.begin(), ev.end(), [](const auto &x) {
              return !x.is_string() ||
                     Trim(x.template get<std::string>()).empty();
            }))
          throw SemanticError("tma_group2_barrier_owner",
                              "completion owner requires source evidence");
        auto rank = Unsigned(JsonInteger(contract["completion_cta_rank"]),
                             "completion rank", UINT32_MAX);
        if (std::holds_alternative<ClusterSharedPointer>(value) &&
            *options.completion_rank != rank)
          throw SemanticError("tma_completion_owner_mismatch",
                              "owner contract conflicts with pointer");
        options.completion_rank = rank;
      } else if (!std::holds_alternative<ClusterSharedPointer>(value)) {
        const auto owner = core_.Owner(e, split ? split->first : token);
        if (!owner) throw SemanticError("tma_group2_barrier_owner",
            "group2 completion address lacks shared-pointer provenance");
        options.completion_rank = *owner;
      }
    }
    // A .shared::cta load writes the executing CTA; with .cta_group::2 its barrier may be in
    // that CTA or in its pair peer (such as a barrier of the pair's leader CTA).
    const auto self = frame.self().value;
    if (spaces[0] == "shared::cta" &&
        (options.cta_group == 1 ? *options.completion_rank != self
                                : *options.completion_rank / 2 != self / 2))
      throw SemanticError("tma_shared_cta_owner", options.cta_group == 1
          ? "local TMA barrier resolves to peer"
          : "group2 TMA barrier is outside the executing CTA pair");
  }
  if (Has(i, "multicast::cluster"))
    options.multicast_mask = Unsigned(core_.ScalarValue(e, ops[3 + im2col], "multicast mask") & 65535,
                                      "multicast mask", UINT32_MAX);
  if (im2col || im2col_store) {
    options.im2col = im2col ? TmaIm2colMode::kOffsets : TmaIm2colMode::kNoOffsets;
    if (im2col) {
      // im2colInfo: {i2cOffW, i2cOffH, i2cOffD} (rank - 2 values, 16-bit unsigned; PTX ISA cp.async.bulk.tensor).
      const auto &info = ops[3];
      if (!info.starts_with('{') || !info.ends_with('}'))
        throw SemanticError("tma_opcode_variant", "im2col TMA needs an im2colInfo vector");
      std::istringstream parts(info.substr(1, info.size() - 2));
      std::string part;
      while (std::getline(parts, part, ','))
        options.im2col_offsets.push_back(static_cast<std::int64_t>(
            Unsigned(core_.ScalarValue(e, Trim(part), "im2col offset") & 65535, "im2col offset", 65535)));
    }
  }
  if (contract.contains("transfer_bytes"))
    options.transfer_bytes =
        Unsigned(JsonInteger(contract["transfer_bytes"]), "transfer bytes");
  auto mapping = DecodeTmaTransfer(descriptor, gather ? gather_origins : origins, options);
  auto resource = descriptor.at("resource").get<std::string>();
  ResolvedTma result;
  result.store = store;
  result.descriptor = std::move(descriptor_key);
  if (reduce) result.reduction_element = descriptor.value("element_name", std::string());
  // Every symbolic coordinate affine: the region's first byte, base + sum of coordinate x
  // stride, as one affine form in element lookups (the class log's δ form, query_log.cpp).
  // A gather's rows are four independent row origins: one form per row ({column, row}).
  if (!opaque_coordinate && std::any_of(affine_coordinates.begin(), affine_coordinates.end(),
                                        [](const auto &c) { return c.has_value(); })) {
    const auto strides = descriptor.value("coordinate_strides_bytes", Json());
    const auto base = descriptor.value("base_byte_offset", Json(0));
    const std::size_t dims = gather ? 2 : origins.size();
    // The form of the region whose coordinate along `dim` is coordinate `index[dim]`.
    const auto region = [&](const std::vector<std::size_t> &index) -> std::optional<AbstractAffine> {
      Integer constant = JsonInteger(base);
      std::vector<AbstractAffine::Term> terms;
      for (std::size_t dim = 0; dim < dims; ++dim) {
        if (!strides[dim].is_number_integer()) return std::nullopt;
        const Integer stride = JsonInteger(strides[dim]);
        const auto &coordinate = affine_coordinates[index[dim]];
        if (!coordinate) { constant += Integer(origins[index[dim]]) * stride; continue; }
        constant += Integer(coordinate->constant) * stride;
        for (auto term : coordinate->terms) {
          const auto coefficient = Int64(Integer(term.coefficient) * stride);
          if (!coefficient) return std::nullopt;
          term.coefficient = *coefficient;
          terms.push_back(std::move(term));
        }
      }
      const auto fitted = Int64(constant);
      if (!fitted) return std::nullopt;
      return AbstractAffine{*fitted, std::move(terms)};
    };
    // The same region's exact first byte when its symbolic coordinates are all table atoms.
    const auto valued = [&](const std::vector<std::size_t> &index) -> std::optional<std::int64_t> {
      Integer value = JsonInteger(base);
      for (std::size_t dim = 0; dim < dims; ++dim) {
        const auto k = index[dim];
        if (!symbolic_coordinates[k]) value += Integer(origins[k]) * JsonInteger(strides[dim]);
        else if (exact_coordinates[k]) value += *exact_coordinates[k] * JsonInteger(strides[dim]);
        else return std::nullopt;
      }
      return Int64(value);
    };
    if (strides.is_array() && strides.size() == dims && base.is_number_integer()) {
      std::vector<std::vector<std::size_t>> regions;
      if (gather) regions = {{0, 1}, {0, 2}, {0, 3}, {0, 4}};
      else {
        regions.emplace_back(dims);
        for (std::size_t dim = 0; dim < dims; ++dim) regions.back()[dim] = dim;
      }
      for (const auto &index : regions) {
        auto form = region(index);
        if (!form) { result.region_affine.clear(); result.region_valued.clear(); break; }
        result.region_affine.push_back(std::move(*form));
        result.region_valued.push_back(valued(index));
      }
    }
  }
  result.pairs.reserve(mapping.segments.size());
  const bool known_resource = resource != "unresolved";
  // An abstract segment's global footprint is its region: the box at the TMA's coordinates (one
  // per gather row), which the address model covers as a whole (symbolic_address_model.cpp,
  // tma_region). So one region binding per row serves every abstract segment of that row: its
  // expression, the offset-0 placement when the resource is known, and its patch, appended at the
  // row's first abstract segment. A segment's place in the region is its pair's logical offset and
  // bytes. O(descriptor text) per row and O(1) per segment.
  constexpr std::size_t kRegionRows = 4; // a tile::gather4's rows; one region otherwise
  std::array<bool, kRegionRows> abstract_rows{};
  for (const auto &s : mapping.segments)
    if (s.abstract_global) abstract_rows.at(gather ? s.gather_row : 0) = true;
  // The exact step count: each abstract row's region steps; a global_offset segment's placement;
  // every segment's shared binding; then the completions.
  std::size_t step_count = mapping.completions.size();
  for (const bool row : abstract_rows) step_count += row ? 2 + std::size_t(known_resource) : 0;
  for (const auto &s : mapping.segments) step_count += 1 + (!s.abstract_global && s.global_offset ? 1 : 0);
  steps.reserve(step_count);
  // Places only for a tile with abstract segments (one closure per such TMA).
  const auto places = std::any_of(abstract_rows.begin(), abstract_rows.end(), [](bool row) { return row; })
      ? TmaRegionPlaces(descriptor, gather, symbolic_coordinates, ranges)
      : std::function<std::optional<TmaRegionPlace>(const TmaTransferSegment &)>{};
  std::array<std::optional<std::size_t>, kRegionRows> region_steps; // each row's ExpressionStep
  for (const auto &s : mapping.segments) {
    std::optional<std::size_t> global;
    if (s.abstract_global) {
      auto &region = region_steps.at(gather ? s.gather_row : 0);
      if (!region) {
        const auto occurrence = Json::array({frame.Json(frame.self()), facts.Warp(*core_.active_lane_),
                                             facts.LaneId(*core_.active_lane_), e.instruction_id(), e.occurrence()});
        // A gather row is the map's one-row box at {column, row}: the region covers that row.
        auto coordinates = gather ? Json::array({coordinate_expressions.at(0), coordinate_expressions.at(1 + s.gather_row)})
                                  : coordinate_expressions;
        auto serialized = Json{{"operator", "tma_region"}, {"descriptor", descriptor},
                               {"coordinates", std::move(coordinates)}, {"occurrence", occurrence}}.dump();
        region = steps.size();
        steps.push_back({ExpressionStep{"global",serialized,{},std::string("unresolved"),{}}});
        // A dynamic origin does not erase a descriptor's known global allocation.
        // MemoryResource may throw here and leave the binding half-patched.
        PatchStep patch{*region, {}, {}, std::move(serialized)};
        if (known_resource) {
          auto placement = MemoryResource(resource, 0, 0);
          // The placement binding's allocation and offset, from its step (which the
          // stored binding equals).
          patch.allocation = placement.key;
          patch.offset = placement.offset;
          steps.push_back({std::move(placement)});
        }
        steps.push_back({std::move(patch)});
      }
      global = *region;
    } else if (s.global_offset) {
      auto placement = MemoryResource(resource, *s.global_offset, s.bytes);
      global = steps.size();
      steps.push_back({std::move(placement)});
    }
    auto sh = core_.BindStep("shared", "physical.shared.cta.0", s.shared_offset, s.bytes,
                             frame.Rank(s.target_rank));
    result.pairs.push_back({global, steps.size(), s.bytes, s.logical_offset, s.target_rank,
                            s.abstract_global ? places(s) : std::nullopt});
    steps.push_back({std::move(sh)});
  }
  for (const auto &c : mapping.completions) {
    if (!barrier_offset)
      throw SemanticError("tma_completion", "completion has no barrier");
    BarrierStep step{{BarrierKey::Kind::Physical, frame.Rank(c.rank), std::to_string(*barrier_offset)}};
    result.completions.emplace_back(steps.size(), c.bytes);
    steps.push_back({std::move(step)});
  }
  return result;
}
} // namespace sentryward::frontend::ptx
