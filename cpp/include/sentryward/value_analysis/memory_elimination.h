#pragma once

#include <bitset>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "sentryward/value_ir/graph.h"
#include "sentryward/value_analysis/memory_actions.h"

namespace sentryward::value_analysis {

struct AllocationInfo final {
  std::string identity;
  bool has_initial_contents = false;
  bool output = false;
};

// A trusted tensor_properties record of a read-only input object (docs/input-json.md):
// every element, read as `element_type`, lies in [lower, upper]; an absent bound is one
// outside the signed 64-bit range (never used). Injective: distinct elements differ.
// field_values: every field_bits-wide bit field of every element (fields start at the
// element's least significant bit, so every byte of the object holds 8/field_bits whole
// fields) holds a value whose bit is set in `field_values`; field_bits is 0 without it.
struct TensorPropertyFact final {
  std::string object, element_type;
  std::optional<std::int64_t> lower, upper;
  bool injective = false;
  unsigned field_bits = 0;
  std::bitset<256> field_values;
  // injective_within_rows (input tensor_properties): the object is a sequence of rows
  // of row_elements elements; within a row its first distinct_elements elements hold pairwise different
  // values. 0: not declared.
  std::uint64_t row_elements = 0, distinct_elements = 0;
};
// Whether two element atoms (no element function) of one object/type are different elements of one row
// within its distinct prefix (TensorPropertyFact::row_elements): then their values differ. element_offset
// is in bytes; the element width comes from the type name's bit count. O(1).
[[nodiscard]] inline bool rowDistinctElements(const TensorPropertyFact& fact, const SymbolicAddressTerm& x,
    const SymbolicAddressTerm& y) noexcept {
  if (!fact.row_elements || !fact.distinct_elements || x.object != y.object || x.element_type != y.element_type ||
      !x.function.empty() || !y.function.empty() || x.element_offset == y.element_offset ||
      x.element_offset < 0 || y.element_offset < 0 || fact.element_type.size() < 2) return false;
  unsigned bits = 0;
  for (std::size_t i = 1; i < fact.element_type.size(); ++i) {
    const char c = fact.element_type[i];
    if (c < '0' || c > '9') return false;
    bits = bits * 10 + unsigned(c - '0');
  }
  if (!bits || bits % 8) return false;
  const auto bytes = std::int64_t(bits / 8);
  if (x.element_offset % bytes || y.element_offset % bytes) return false;
  const auto ex = std::uint64_t(x.element_offset / bytes), ey = std::uint64_t(y.element_offset / bytes);
  return ex / fact.row_elements == ey / fact.row_elements && ex % fact.row_elements < fact.distinct_elements &&
         ey % fact.row_elements < fact.distinct_elements;
}
// The record of an input object (by its name) that declares field values, or null. O(records).
[[nodiscard]] inline const TensorPropertyFact* findFieldValues(std::span<const TensorPropertyFact> facts,
    std::string_view object) noexcept {
  for (const auto& fact : facts)
    if (fact.object == object && fact.field_bits) return &fact;
  return nullptr;
}
// The record that describes a symbolic term's atoms: the first one listed for its object
// read as its element type, or null. The one lookup of every consumer. O(records).
[[nodiscard]] inline const TensorPropertyFact* findTensorProperty(std::span<const TensorPropertyFact> facts,
    const SymbolicAddressTerm& term) noexcept {
  for (const auto& fact : facts)
    if (fact.object == term.object && fact.element_type == term.element_type) return &fact;
  return nullptr;
}
// The bounds [lower, upper] of a symbolic term's atom: an element function's own (stated with the
// term), else its element's record (findTensorProperty); nullopt without both. O(records).
[[nodiscard]] inline std::optional<std::pair<std::int64_t, std::int64_t>> termBounds(
    std::span<const TensorPropertyFact> facts, const SymbolicAddressTerm& term) noexcept {
  if (!term.function.empty()) return std::pair{term.lower, term.upper};
  const auto* fact = findTensorProperty(facts, term);
  if (!fact || !fact->lower || !fact->upper) return std::nullopt;
  return std::pair{*fact->lower, *fact->upper};
}

// A shared window read (frontend value_ir_memory.hpp): a Load of a whole statically declared
// `.shared` object (T[S / w]) standing for one data-dependent w-byte read in the CTA's window. Its
// native modifiers are exactly {kSharedWindowRead}; its address operand is the object's literal
// window address. The one test of every consumer (memory link, serialization, elimination).
inline constexpr std::string_view kSharedWindowRead = "shared_window_read";
[[nodiscard]] inline bool sharedWindowReadModifiers(std::span<const std::string> modifiers) noexcept {
  return modifiers.size() == 1 && modifiers.front() == kSharedWindowRead;
}

enum class MemoryOrderBasis { Verified, TrustedReference };

// The caller supplies a complete execution order and its correctness basis.
struct CheckedOrderContract final {
  bool synchronization_checked = false;
  bool race_free = false;
  bool lifetimes_checked = false;
  std::vector<AllocationInfo> allocations;
  MemoryOrderBasis basis = MemoryOrderBasis::Verified;
  // Write-obligation groups (OrderedMemoryAction::duplicate_write_group) from this index on are
  // same-value write obligations (docs/assumptions.md, "Same-value writes"); the earlier ones
  // are duplicate TMA stores. SIZE_MAX when there are none.
  std::size_t same_value_groups_begin = SIZE_MAX;
  // Decide aliasing between symbolic segments (SymbolicPosition); empty without properties.
  std::vector<TensorPropertyFact> tensor_properties = {};
  [[nodiscard]] bool permitsElimination() const noexcept {
    return basis == MemoryOrderBasis::TrustedReference ||
        (synchronization_checked && race_free && lifetimes_checked);
  }
};

struct InitialMemorySymbol final {
  std::size_t id;
  ConstantRegion region;
  value_ir::ValueType type;
};

struct ReinterpretedRead final {
  // Extract type.bitSize() bits at byte_offset in PTX little-endian order.
  std::variant<value_ir::Value, InitialMemorySymbol> source;
  value_ir::ValueType type;
  std::uint64_t byte_offset = 0;
};
struct AssembledRead final {
  value_ir::ValueType type;
  // Logical value byte order; the first piece supplies the low bits.
  std::vector<ReinterpretedRead> pieces;
};
using ReadReplacement = std::variant<value_ir::Value, InitialMemorySymbol, ReinterpretedRead, AssembledRead>;

// A block copies bytes, repeated over axes; axis zero is innermost.
struct ViewAxis final {
  std::uint64_t count, source_stride, result_stride;
  friend bool operator==(const ViewAxis&, const ViewAxis&) = default;
};
using ViewSource = std::variant<value_ir::Value, InitialMemorySymbol>;
struct IndexedValueBinding final {
  value_ir::Value leaf;
  std::int64_t base = 0, stride = 0;
  std::optional<InitialMemorySymbol> initial;
  bool fixed = false;
  // A slice of one already-computed value (including its exact occurrence).
  // The index map yields a byte offset, not a scalar value. The enclosing
  // IndexedSource's bindings must not capture this producer's own leaves.
  std::optional<value_ir::Value> producer = {};
  // True only after structural validation of all finite members: the producer
  // is a scalar expression template whose leaves use this same binding scope.
  // False keeps an exact computed occurrence opaque (e.g. one MMA result).
  bool producer_uses_bindings = false;
  // A finite, validated two-axis index map. A zero period is the affine case;
  // otherwise use base + stride*(i % period) + outer_stride*(i / period).
  // These coefficients never encode a table of concrete member sources.
  std::uint64_t period = 0;
  std::int64_t outer_stride = 0;
  // Decode a narrower floating field before interpreting this scalar use.
  // Example: a bf16 field promoted to f32 by shifting its bits left by 16.
  std::optional<value_ir::ElementType> numerical_field = {};
  // Bounded additional radix carries: sum(coefficient * floor(i/divisor)).
  // Each extension is zero throughout the already-validated prefix. The
  // matcher validates subsequent records; this is not extrapolation by samples.
  struct QuotientTerm {
    std::uint64_t divisor;
    std::int64_t coefficient;
    bool operator==(const QuotientTerm&) const = default;
  };
  std::vector<QuotientTerm> quotient_terms = {};
  // Scalar literal map only: coefficients denote the exact bit index, and
  // the value is 1 << index. Never applies to an address or producer offset.
  bool power_of_two = false;
  // A family of TMA region fragment Loads (PureSourceTemplates): `leaf` is one fragment Load
  // (MemoryAttributes::region_offset) of an allocation no action writes (a symbolic initial
  // read) whose address is its region's origin plus its place (frontend ResolvedTma). The
  // coordinate is the place: member i is the fragment at place base + stride*i of the leaf's
  // region, its bytes are the allocation's cells at the origin plus that place, and a guarded
  // fragment is zero where the region's guard is false. Every member shares the leaf's origin,
  // guard, allocation and width (the template signature). Never a coordinate value: a
  // consumer that reads a binding as its coordinate refuses it.
  bool region_fragment = false;
  // A grid family's induction value (PureSourceTemplates Offset form): the use has one child,
  // the chain's base, and the value is that base plus the mapped coordinate, in the leaf's
  // integer type (wrapping). Never a coordinate value on its own.
  bool addend = false;
};
// Evaluate the coordinate map (bit index, not decoded value, for power_of_two).
std::optional<std::int64_t> indexedBindingValue(const IndexedValueBinding&,std::uint64_t);
// An immutable use DAG. Two uses of one Value may have different maps; equal
// uses share this node. Children follow operand positions, not variable names.
// Refinement replaces only changed ancestors, never expands a shared subtree.
struct IndexedSourceUse final {
  enum class Kind { Exact, Binding, Operands, Conversion, Selected, Forward,
                    NonzeroSelect, OneHotLiteral, BitTestSelect, MemberTemplate, CoordinateMap,
                    Component, SiblingMember };
  // Component children are [matrix use, index use for each axis]. All use
  // maps share the reader coordinate, but each has its own producer/member
  // mapping. In particular the matrix may be fixed while its indices vary.
  // Payload projection is composed with these indices, never with a sampled
  // representative's component. Temporal producer identity stays in prototype.
  // CoordinateMap composes base + stride*i with one existing use DAG. It
  // changes a use coordinate, never a producer occurrence or memory binding.
  // MemberTemplate is an existing Value template, not an inferred common
  // expression. binding.base/stride map the enclosing index to its instance.
  // Children are obtained from Graph's existing operand bindings on demand.
  // OneHotLiteral is an exact literal in a bit-mask operand position; its
  // refinement may bind the bit index. It has the same value as prototype.
  // NonzeroSelect children are [integer test value, nonzero arm, zero arm].
  // It canonicalizes eq/ne-to-zero with exchanged arms without choosing one.
  // SiblingMember has no children: its binding (leaf, base) names one interned column of
  // concrete Values, member t of the context index's one binder being the column's t-th
  // Value (scalar fold only; lane siblings, scalar_lowering_siblings.hpp).
  value_ir::Value prototype;
  Kind kind = Kind::Exact;
  // Binding nodes use this payload; BitTestSelect reuses its coordinate map
  // for the tested bit index (not a substitution for the result Value).
  // BitTestSelect children are [mask, bit-set arm, bit-clear arm].
  // Do not reserve the full producer,
  // type and initial-memory record in every pure-operation use node.
  std::shared_ptr<const IndexedValueBinding> binding;
  std::vector<std::shared_ptr<const IndexedSourceUse>> children;
};
// One source expression with affine/mixed-radix use bindings; no source list.
struct IndexedSource final {
  value_ir::Value prototype;
  std::uint64_t count = 0;
  // Evaluation follows this DAG. A printable binding summary is generated
  // on demand, never copied and retained alongside every source expression.
  std::shared_ptr<const IndexedSourceUse> root;
  // An exactly validated finite grid mask, not a table of source fragments.
  // Keep the source when (row-column >= diagonal) == lower; otherwise zero.
  // row=i/columns and column=i%columns. Only constant zero is elided.
  struct ZeroMask final {
    std::uint64_t columns;
    std::int64_t diagonal;
    bool lower = true;
  };
  std::optional<ZeroMask> zero_mask = {};
};
std::vector<IndexedValueBinding> indexedSourceBindings(const IndexedSource&);
struct ViewBlock final {
  std::size_t source;
  std::uint64_t source_offset, result_offset, bytes;
  std::vector<ViewAxis> axes;
  friend bool operator==(const ViewBlock&,const ViewBlock&) = default;
};
enum class MemoryViewKind { Element, Slice, Layout, Segmented };
struct MemoryView final {
  value_ir::ValueType type;
  MemoryViewKind kind;
  std::vector<ViewSource> sources;
  std::vector<ViewBlock> blocks;
  // Row-major coordinates for an element of a statically shaped producer.
  std::vector<std::uint64_t> indices;
  std::shared_ptr<const IndexedSource> indexed_source = {};
};
struct ReadRegion final {
  std::uint64_t begin, bytes;
  MemoryView view;
};
// Disjoint result domains with independent source rules.
struct PartitionedRead final {
  value_ir::ValueType type;
  std::vector<ReadRegion> regions;
  // These domains retain existing Value templates. Consumers must not undo
  // the partition by trying to match their mathematical expression trees.
  bool template_domains = false;
};
using NormalizedRead = std::variant<value_ir::Value, InitialMemorySymbol, MemoryView, PartitionedRead>;
using NormalizedReadReference = std::variant<const value_ir::Value*, const InitialMemorySymbol*, const MemoryView*, const PartitionedRead*>;

// The contents of a cell that reduction stores combined into: base (op)
// contributions..., elementwise over elements of `element`. The base is the cell's
// prior stored bytes (a value at a byte offset), or absent for the initial contents. Every
// contribution is a stored payload at a byte offset. The order of contributions is
// immaterial: add (ideal-real or modulo 2^w), min and max are commutative and associative.
struct ReducedContents final {
  std::string operation;
  value_ir::ElementType element;
  std::optional<std::pair<value_ir::Value, std::uint64_t>> base;
  std::vector<std::pair<value_ir::Value, std::uint64_t>> contributions;
  // The reduction store of each contribution (same positions as `contributions`): class mode
  // attributes each contribution to the unit that executed it (ScalarFoldLowering::reducedOutput).
  std::vector<MemoryInstance> writers = {};
};

// A load of whole reduced elements (one or more adjacent reduced cells, nothing else): result
// byte `begin` of element k holds the contents of cell k at the time of the read. The records
// are snapshots: a later combination into a cell copies the cell's record first (Cell::reduced).
// No ReadReplacement: consumers of raw or normalized reads see no substitution for the Load.
struct ReducedReadElement final {
  ConstantRegion region;
  std::uint64_t begin = 0;
  std::shared_ptr<const ReducedContents> contents;
};
struct ReducedRead final {
  value_ir::ValueType type;
  std::vector<ReducedReadElement> elements;
};

// A store at a symbolic position over constant-region cells (memory_elimination.cpp
// "scatter over constant cells"): it writes the cell exactly when its atom equals atom_value
// (coefficient x atom_value + the store's constant part = the cell's offset). The cell's value is the
// stored payload `value` at `value_byte_offset` then; otherwise the cell keeps its earlier contents.
struct ScatterWrite final {
  value_ir::Value value;
  std::uint64_t value_byte_offset = 0;
  SymbolicAddressTerm term;
  std::int64_t atom_value = 0;
  MemoryInstance writer;
};
struct OutputWrite final {
  // With a nonempty `base`, region.offset is the constant part of a symbolic position
  // (SymbolicPosition): the bytes lie at region.offset + sum(coefficient x element).
  ConstantRegion region;
  value_ir::Value value;
  MemoryInstance writer;
  std::uint64_t value_byte_offset = 0;
  // Numerical interpretation recovered from a byte-storage view. Keep the
  // range and its source mapping intact instead of exporting scalar pieces.
  std::optional<value_ir::ElementType> element_type = {};
  std::vector<SymbolicAddressTerm> base = {};
  // Set for a reduced cell; `value` is then its last contribution (provenance only).
  std::shared_ptr<const ReducedContents> reduced = {};
  // Set for a cell that symbolic stores may overwrite (ScatterWrite, in store order; their atoms make at
  // most one of them take the cell): `value` at `value_byte_offset` is the cell's contents before them.
  std::shared_ptr<const std::vector<ScatterWrite>> scatter = {};
};

// A numerical output domain planned from existing finite read-substitution
// pieces. This is a query view, not a new write family or execution order.
// Original OutputWrites remain available for provenance and diagnostics.
struct OutputViewDomain final {
  // offset is the physical base; bytes is the number of logical payload
  // bytes. shape/strides describe any holes, never a covering memory range.
  ConstantRegion region;
  value_ir::ElementType element_type;
  MemoryView view;
  std::vector<std::uint64_t> shape, strides_bytes;
  std::uint64_t source_byte_offset = 0;
};
struct OutputViewGroup final {
  // Member records, ascending; records of other groups may lie between them.
  std::vector<std::size_t> records;
  std::vector<OutputViewDomain> domains;
};

struct InitialReadFamily final {
  MemoryInstance first;
  std::size_t count;
  std::int64_t byte_stride;
  InitialMemorySymbol initial;
  std::int64_t symbol_stride = 1;
};

// A constant source mapping over a contiguous domain of spatial instances.
struct SharedReadFamily final {
  MemoryInstance first;
  std::size_t count;
  MemoryInstance prototype;
};

// The run-length family holding `key` in `families` (keyed by each family's first instance,
// whose `first` and `count` members give the run of instances of one node), or null.
// O(log families).
template<class Families>
[[nodiscard]] const typename Families::mapped_type* findRun(const Families& families,MemoryInstance key) {
  const auto it=families.upper_bound(key);
  if(it==families.begin())return nullptr;
  const auto& family=std::prev(it)->second;
  if(key.node!=family.first.node || key.instance<family.first.instance ||
     key.instance-family.first.instance>=family.count)return nullptr;
  return &family;
}

// A read-from certificate, produced while ordered reads are resolved. Every
// member has been checked against the current memory state, not inferred from
// endpoints. One producer node (temporal occurrence) supplies a spatial domain:
// source byte offset = source_offset + byte_stride * (instance-first.instance).
// It never merges different execution occurrences or hides a source table.
struct ReadSlicePattern final {
  MemoryInstance first;
  std::size_t count;
  value_ir::Value source;
  std::uint64_t bytes, source_offset;
  std::int64_t byte_stride = 0;
  std::uint64_t result_offset = 0;
  std::int64_t source_instance_stride = 0;
  // An exact Value can carry interpretation annotations. Only plain Values
  // may vary their instance here; never silently rebind annotation operands.
  [[nodiscard]] bool sameSourceTemplate(const value_ir::Value& other) const {
    if(source==other)return true;
    const auto plain=[](const value_ir::Value& v) {
      return v.isBare() && !v.pointer();
    };
    return plain(source) && plain(other) && source.graphIdentity()==other.graphIdentity() &&
        source.nodeId()==other.nodeId() && source.resultIndex()==other.resultIndex();
  }
  [[nodiscard]] bool mapsTo(std::size_t member,const value_ir::Value& value,
      std::uint64_t offset) const {
    if(member<first.instance || member-first.instance>=count || !sameSourceTemplate(value))return false;
    const auto i=static_cast<__int128>(member-first.instance);
    return static_cast<__int128>(source.instanceIndex())+source_instance_stride*i==value.instanceIndex() &&
        static_cast<__int128>(source_offset)+byte_stride*i==offset;
  }
};

struct OutputWriteFamily final {
  MemoryInstance first;
  std::size_t count;
  ConstantRegion region;
  std::int64_t byte_stride;
  [[nodiscard]] OutputWrite at(const value_ir::Graph& graph,std::size_t index) const {
    if(index>=count)throw std::out_of_range("output family instance");
    auto location=region;
    const auto offset=static_cast<__int128>(region.offset)+static_cast<__int128>(byte_stride)*index;
    if(offset<0 || offset>UINT64_MAX || first.instance>SIZE_MAX-index)
      throw std::logic_error("invalid output family");
    location.offset=static_cast<std::uint64_t>(offset);
    const MemoryInstance writer{first.node,first.instance+index};
    return {location,graph.node(writer.node).instanceOperands(writer.instance).at(1),writer,0};
  }
};

struct MemoryEliminationDiagnostic final {
  std::string code;
  std::string message;
  std::optional<MemoryInstance> operation;
  // Chosen by the order-free failure identity (eliminateMemory): the
  // dynamic-address failure with the least static key, every failing action
  // having a complete key. Independent of the order the actions came in.
  bool order_free = false;
};

struct MemoryEliminationResult final {
  // Original Load leaves, retained only after the complete action census has
  // excluded writes to their allocation. Addresses and occurrences stay in IR.
  std::map<MemoryInstance, ConstantRegion> symbolic_initial_reads;
  // The subset read at a symbolic position of a written allocation, with that exact
  // position: the bytes are at constant.offset + sum(coefficient x element).
  std::map<MemoryInstance, SymbolicPosition> symbolic_read_positions;
  bool complete = false;
  std::map<MemoryInstance, ReadReplacement> reads;
  // Loads of reduced elements (ReducedRead), each by its own instance (never shared or
  // aliased); disjoint from `reads` and from the symbolic initial reads.
  std::map<MemoryInstance, ReducedRead> reduced_reads;
  std::map<MemoryInstance, SharedReadFamily> shared_read_families;
  // Result-fragment domains, then spatial domains. Native fragments are
  // certified at resolution too, not reconstructed from AssembledRead later.
  std::map<std::pair<std::size_t,std::uint64_t>,
      std::map<std::size_t,ReadSlicePattern>> read_slice_patterns;
  std::size_t shared_read_instances = 0;
  std::vector<OutputWrite> outputs;
  std::vector<OutputWriteFamily> output_families;
  // The contract's premises: for outputs at symbolic positions (OutputWrite::base) and
  // the field values of input objects (sparse MMA metadata validity, scalar fold).
  std::vector<TensorPropertyFact> tensor_properties;
  std::vector<InitialMemorySymbol> initial_memory;
  // Intermediate allocations (no initial contents) with bytes loaded before any covering store.
  // Those bytes are opaque initial symbols here; the scalar fold refuses any output that still
  // depends on them (lowerScalarFold), so they may only be read and then discarded.
  std::set<std::string> unwritten_read_allocations;
  std::map<MemoryInstance,InitialReadFamily> initial_read_families;
  std::size_t processed_families = 0;
  std::optional<MemoryEliminationDiagnostic> diagnostic;
  std::size_t processed_actions = 0;
  // Stores folded into constant cells as ScatterWrite records.
  std::size_t scattered_stores = 0;
  std::size_t duplicate_write_value_checks = 0;
  // Same-value write obligations: their store actions not yet processed when elimination
  // stopped (SIZE_MAX before the action census, 0 once complete). A failed comparison names
  // the write whose bytes were not proven equal; it is kept when the diagnostic takes another
  // failure's identity.
  std::size_t pending_same_value_writes = 0;
  std::optional<MemoryInstance> unproven_same_value_write;
  bool views_normalized = false;
  std::map<MemoryInstance, NormalizedRead> normalized_reads;
  std::map<MemoryInstance,MemoryInstance> normalized_read_aliases;
  std::map<std::size_t,OutputViewGroup> normalized_output_groups;
  // Membership in the existing finite output record list. This does not
  // enumerate members of a compressed family or encode source expressions.
  std::vector<bool> normalized_output_members;
  [[nodiscard]] const ReadSlicePattern* readSlicePattern(MemoryInstance key,
      std::uint64_t offset=0,std::uint64_t width=0) const {
    auto it=read_slice_patterns.upper_bound({key.node,offset});
    if(it==read_slice_patterns.begin())return nullptr;
    const auto& [domain,patterns]=*std::prev(it);
    if(domain.first!=key.node)return nullptr;
    auto member=patterns.upper_bound(key.instance);
    if(member==patterns.begin())return nullptr;
    const auto& pattern=std::prev(member)->second;
    return key.instance>=pattern.first.instance && key.instance-pattern.first.instance<pattern.count &&
        offset>=pattern.result_offset && offset-pattern.result_offset<=pattern.bytes &&
        width<=pattern.bytes-(offset-pattern.result_offset) ? &pattern : nullptr;
  }
  // Online proof construction, O(log stored domains), with O(1) local work.
  // Call only when the read has been resolved; unsupported sources simply
  // have no certificate. The raw replacement remains available for provenance.
  void recordInitialRead(MemoryInstance key,const InitialMemorySymbol& input) {
    const auto* initial=&input;
    auto next=initial_read_families.lower_bound(key);
    if(next!=initial_read_families.begin()) {
      auto previous=std::prev(next);auto& p=previous->second;
      if(p.first.node==key.node && key.instance>=p.first.instance &&
          key.instance-p.first.instance==p.count && p.initial.type==initial->type &&
          p.initial.region.allocation==initial->region.allocation &&
          p.initial.region.bytes==initial->region.bytes) {
        const auto bytes=static_cast<__int128>(initial->region.offset)-p.initial.region.offset;
        const auto ids=static_cast<__int128>(initial->id)-p.initial.id;
        if((p.count==1 && bytes>=INT64_MIN && bytes<=INT64_MAX && ids>=INT64_MIN && ids<=INT64_MAX) ||
            (bytes==static_cast<__int128>(p.byte_stride)*p.count &&
             ids==static_cast<__int128>(p.symbol_stride)*p.count)) {
          if(p.count==1){p.byte_stride=static_cast<std::int64_t>(bytes);p.symbol_stride=static_cast<std::int64_t>(ids);}
          ++p.count;return;
        }
      }
    }
    initial_read_families.emplace(key,InitialReadFamily{key,1,0,*initial,0});return;
  }
  void recordReadSlice(MemoryInstance key,const ReadReplacement& replacement,
      std::uint64_t result_offset=0) {
    if(const auto* assembly=std::get_if<AssembledRead>(&replacement)) {
      // These are already resolved read-from fragments, not member samples.
      // Retain each exact result-byte domain, including holes occupied by
      // initial-memory sources. Never infer relationships between writers.
      auto cursor=result_offset;
      for(const auto& piece:assembly->pieces) {
        const auto bits=piece.type.bitSize();
        if(bits%8 || bits/8>UINT64_MAX-cursor)
          throw std::length_error("read slice fragment extent overflow");
        recordReadSlice(key,ReadReplacement{piece},cursor);
        cursor+=bits/8;
      }
      return;
    }
    const value_ir::Value* source=nullptr;
    std::uint64_t offset=0,bytes=0;
    if(const auto* value=std::get_if<value_ir::Value>(&replacement))source=value;
    else if(const auto* slice=std::get_if<ReinterpretedRead>(&replacement)) {
      source=std::get_if<value_ir::Value>(&slice->source);
      offset=slice->byte_offset;bytes=slice->type.bitSize()/8;
    }
    if(!source || !bytes)return; // Whole-value reads need a typed slice first.
    auto& patterns=read_slice_patterns[{key.node,result_offset}];
    auto next=patterns.lower_bound(key.instance);
    const auto join=[&](auto current) {
      auto& previous=current->second;
      while(next!=patterns.end() && next->first>=previous.first.instance &&
            next->first-previous.first.instance==previous.count &&
            previous.sameSourceTemplate(next->second.source) && next->second.bytes==previous.bytes &&
            (next->second.count==1 || (next->second.byte_stride==previous.byte_stride &&
                next->second.source_instance_stride==previous.source_instance_stride)) &&
            static_cast<__int128>(next->second.source.instanceIndex())==
                static_cast<__int128>(previous.source.instanceIndex())+
                static_cast<__int128>(previous.source_instance_stride)*previous.count &&
            static_cast<__int128>(next->second.source_offset)==static_cast<__int128>(previous.source_offset)+
                static_cast<__int128>(previous.byte_stride)*previous.count) {
        if(next->second.count>SIZE_MAX-previous.count)throw std::length_error("read slice domain overflow");
        previous.count+=next->second.count;next=patterns.erase(next);
      }
    };
    if(next!=patterns.begin()) {
      auto& previous=std::prev(next)->second;
      if(previous.first.node==key.node && previous.sameSourceTemplate(*source) &&
         previous.bytes==bytes && key.instance>=previous.first.instance &&
         key.instance-previous.first.instance==previous.count) {
        const auto delta=static_cast<__int128>(offset)-previous.source_offset;
        const auto instance_delta=static_cast<__int128>(source->instanceIndex())-previous.source.instanceIndex();
        if(previous.count==1 && delta>=INT64_MIN && delta<=INT64_MAX &&
            instance_delta>=INT64_MIN && instance_delta<=INT64_MAX) {
          previous.byte_stride=static_cast<std::int64_t>(delta);
          previous.source_instance_stride=static_cast<std::int64_t>(instance_delta);
          ++previous.count;join(std::prev(next));return;
        }
        if(delta==static_cast<__int128>(previous.byte_stride)*previous.count &&
            instance_delta==static_cast<__int128>(previous.source_instance_stride)*previous.count) {
          ++previous.count;join(std::prev(next));return;
        }
      }
    }
    auto [inserted,added]=patterns.emplace(key.instance,ReadSlicePattern{key,1,*source,bytes,offset,0,result_offset});
    if(!added)
      throw std::logic_error("read-from slice certificate recorded twice");
    // A late earlier member can extend an already certified affine domain.
    // Every removed domain is merged once, so total joining is amortized linear.
    if(next!=patterns.end() && next->first-key.instance==1) {
      const auto delta=static_cast<__int128>(next->second.source_offset)-offset;
      const auto instance_delta=static_cast<__int128>(next->second.source.instanceIndex())-source->instanceIndex();
      if(delta>=INT64_MIN && delta<=INT64_MAX && instance_delta>=INT64_MIN && instance_delta<=INT64_MAX) {
        inserted->second.byte_stride=static_cast<std::int64_t>(delta);
        inserted->second.source_instance_stride=static_cast<std::int64_t>(instance_delta);join(inserted);
      }
    }
  }
  [[nodiscard]] MemoryInstance canonicalRead(MemoryInstance key) const {
    if(const auto* family=findRun(shared_read_families,key))return family->prototype;
    return key;
  }
  [[nodiscard]] const ReadReplacement* readReplacement(MemoryInstance key) const {
    const auto it=reads.find(canonicalRead(key));
    return it==reads.end()?nullptr:&it->second;
  }
  void shareRead(MemoryInstance key,MemoryInstance prototype) {
    prototype=canonicalRead(prototype);
    if(key==prototype || key.node!=prototype.node || !reads.contains(prototype) ||
       reads.contains(key) || canonicalRead(key)!=key)
      throw std::invalid_argument("invalid shared read mapping");
    auto next=shared_read_families.lower_bound(key);
    auto current=shared_read_families.end();
    if(next!=shared_read_families.begin()) {
      auto previous=std::prev(next);
      auto& family=previous->second;
      if(family.first.node==key.node && family.prototype==prototype &&
         key.instance-family.first.instance==family.count) {
        ++family.count;current=previous;
      }
    }
    if(current==shared_read_families.end())
      current=shared_read_families.emplace(key,SharedReadFamily{key,1,prototype}).first;
    auto& family=current->second;
    if(next!=shared_read_families.end() && next->first.node==key.node &&
       next->second.prototype==prototype &&
       next->first.instance-family.first.instance==family.count) {
      family.count+=next->second.count;shared_read_families.erase(next);
    }
    ++shared_read_instances;
  }
  [[nodiscard]] std::size_t outputCount() const {
    auto count=outputs.size();
    for(const auto& family:output_families) {
      if(family.count>SIZE_MAX-count)throw std::length_error("output count overflow");
      count+=family.count;
    }
    return count;
  }
  template<class Visitor> void forEachOutput(const value_ir::Graph& graph,Visitor&& visitor) const {
    for(const auto& output:outputs)visitor(output);
    for(const auto& family:output_families)
      for(std::size_t i=0;i<family.count;++i)visitor(family.at(graph,i));
  }
  [[nodiscard]] std::optional<InitialMemorySymbol> initialRead(MemoryInstance key) const {
    const auto* run=findRun(initial_read_families,key);
    if(!run)return {};
    const auto& family=*run;
    const auto index=key.instance-family.first.instance;
    auto value=family.initial;
    const auto offset=static_cast<__int128>(value.region.offset)+static_cast<__int128>(family.byte_stride)*index;
    if(offset<0 || offset>UINT64_MAX)throw std::logic_error("invalid initial-read family");
    const auto id=static_cast<__int128>(value.id)+static_cast<__int128>(family.symbol_stride)*index;
    if(id<0 || id>UINT64_MAX)throw std::logic_error("invalid initial-read symbol family");
    value.region.offset=static_cast<std::uint64_t>(offset);value.id=static_cast<std::uint64_t>(id);
    return value;
  }
  // References remain valid until the corresponding read maps are modified.
  [[nodiscard]] std::optional<NormalizedReadReference> normalizedRead(MemoryInstance key) const {
    if (!views_normalized) return {};
    key=canonicalRead(key);
    if(const auto alias=normalized_read_aliases.find(key);alias!=normalized_read_aliases.end())
      key=alias->second;
    if (const auto found=normalized_reads.find(key); found!=normalized_reads.end())
      return std::visit([](const auto& value)->NormalizedReadReference { return &value; },found->second);
    if (const auto found=reads.find(key); found!=reads.end())
      if (const auto* initial=std::get_if<InitialMemorySymbol>(&found->second))
        return NormalizedReadReference{initial};
    return {};
  }
};

struct UnitLifting;
// `lifting`: class mode's tables (unit_lifting.h), whose members the same-value write proof
// checks its coordinate-dependent decisions for; null outside class mode.
[[nodiscard]] MemoryEliminationResult eliminateMemory(
    const value_ir::Graph& graph, MemoryActionRange actions,
    const CheckedOrderContract& contract, const UnitLifting* lifting = nullptr);

}  // namespace sentryward::value_analysis
