#include "sentryward/frontend/ptx/slot_resolver.h"
#include "sentryward/frontend/ptx/layouts.h"
#include "sentryward/frontend/ptx/tensor_maps.h"
#include "sentryward/frontend/ptx/value_ir.h"
#include "sentryward/algorithm/memory/symbolic_address_model.h"
#include <algorithm>
#include <array>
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
    Integer offset = 0, period = 1, spanned = 0;
    for (std::size_t dim = 0; dim < dims; ++dim) {
      const Integer extent = JsonInteger(box[dim]), stride = JsonInteger(strides[dim]);
      // Wrapping dimension `dim` (its lower dimensions restart) moves stride - spanned bytes.
      if (dim && last / period != first / period && stride - spanned != width) return place;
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
    if(info.extent && core_.ChecksBounds() && (offset>*info.extent || bytes>*info.extent-offset))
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
      if (p.extent_bytes && core_.ChecksBounds() &&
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
    if (auto a = core_.Shared(e, text, bytes)) {
      if (space == "shared" && a->first != frame.self())
        throw SemanticError("shared_cta_owner",
                            "CTA local address points to another CTA");
      if (a->second + bytes > (1ull << 32)) {
        core_.CheckBounds("shared", "physical.shared.cta.0", a->second, bytes);
        throw SemanticError("invalid_shared_range", "shared range outside u32");
      }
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
  if (space.empty() || space=="generic")
    if (auto owner=core_.GenericOwner(e,base))
      if (auto value=ScalarInteger(v)) {
        if (const Integer place=*value+displacement; place<0 || place+bytes>(Integer(1)<<32))
          core_.CheckBounds("shared","physical.shared.cta.0",place,bytes);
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
        // Its place is that exact offset: checked against a declared extent as a constant one.
        if (bounded.exact)
          core_.CheckBounds(stored.space, stored.allocation, *bounded.exact + displacement, bytes);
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
      // With declared extents the access is checked here, with its witness, before the pointer's
      // own extent below; an offset below the object's base is out of bounds too.
      if (!facts.launch().allocation_extents().empty()) {
        const auto base = frame.Format(MemoryResource(p->resource, 0, 0).key);
        core_.CheckBounds(base.space, base.allocation, p->offset + displacement, bytes);
      }
      auto offset = Unsigned(p->offset + displacement, "pointer offset");
      if (p->extent_bytes && core_.ChecksBounds() &&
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
                                             "shared::cta",
                                             "shared::cluster",
                                             "global",
                                             "bulk_group",
                                             "mbarrier::complete_tx::bytes",
                                             "cta_group::1",
                                             "cta_group::2",
                                             "multicast::cluster",
                                             "L2::cache_hint"};
  std::set<std::string> seen;
  std::vector<std::string> spaces;
  std::uint32_t rank = 0, ranks = 0;
  for (const auto &p : i.modifiers) {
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
  // tile::gather4: a 2D load of four rows, coordinates {column, row0..row3}.
  const bool gather = Has(i, "tile::gather4");
  if (!space_ok || ranks != 1 || !Has(i, completion) || Has(i, other) ||
      !Has(i, "async") || !Has(i, "bulk") || !Has(i, "tensor") ||
      (Has(i, "cta_group::1") && Has(i, "cta_group::2")) ||
      (Has(i, "multicast::cluster") &&
       (store || spaces[0] != "shared::cluster")) ||
      (gather && (store || rank != 2 || Has(i, "tile") || Has(i, "multicast::cluster"))))
    throw SemanticError("tma_opcode_variant",
                        "unsupported TMA tiled copy variant");
  const std::size_t n = store ? 2 : 3;
  if (ops.size() != n + Has(i, "L2::cache_hint") + Has(i, "multicast::cluster"))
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
    origins.push_back(known ? Signed(*known, "tensor coordinate") : 0);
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
    options.multicast_mask = Unsigned(core_.ScalarValue(e, ops[3], "multicast mask") & 65535,
                                      "multicast mask", UINT32_MAX);
  if (contract.contains("transfer_bytes"))
    options.transfer_bytes =
        Unsigned(JsonInteger(contract["transfer_bytes"]), "transfer bytes");
  auto mapping = DecodeTmaTransfer(descriptor, gather ? gather_origins : origins, options);
  auto resource = descriptor.at("resource").get<std::string>();
  ResolvedTma result;
  result.store = store;
  result.descriptor = std::move(descriptor_key);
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
